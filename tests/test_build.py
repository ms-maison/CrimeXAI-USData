from __future__ import annotations

from dataclasses import replace
from datetime import date

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from pyproj import Transformer
from shapely.geometry import box

from crime_xai.config import HistoryFeatureSpec, Period
from crime_xai.features.build import build_crime_history


@pytest.fixture
def small_config(data_config):
    return replace(
        data_config,
        period=Period(date(2014, 1, 1), date(2014, 3, 3), date(2014, 6, 29)),
        splits={"train": (2014, 2014)},
        history=HistoryFeatureSpec(lag_weeks=(1, 4), rings=(1,), ring_weeks=(1, 4)),
    )


def _events_at(
    xy: list[tuple[float, float]], dates: list[str], crs: str, groups: list[str] | None = None
) -> pd.DataFrame:
    to_lonlat = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    lon, lat = to_lonlat.transform(*np.array(xy).T)
    return pd.DataFrame(
        {
            "id": range(len(xy)),
            "date": pd.to_datetime(dates),
            "location_group": groups or ["dwelling"] * len(xy),
            "latitude": lat,
            "longitude": lon,
        }
    )


@pytest.mark.parametrize(
    ("target_groups", "expected"), [(("dwelling",), 1), (("dwelling", "garage"), 2)]
)
def test_panel_counts_only_target_groups(small_config, target_groups, expected):
    cfg = replace(small_config, crime=replace(small_config.crime, target_groups=target_groups))
    boundary = gpd.GeoDataFrame(geometry=[box(440_000, 4_630_000, 441_000, 4_631_000)], crs=cfg.crs)
    events = _events_at(
        [(440_100, 4_630_100), (440_300, 4_630_300), (440_500, 4_630_500)],
        ["2014-03-04", "2014-03-12", "2014-03-12"],
        cfg.crs,
        ["dwelling", "garage", "yard"],
    )
    _, panel = build_crime_history(cfg, events, boundary)
    assert panel["n_events"].sum() == expected


def test_panel_targets_and_lags_line_up(small_config):
    crs = small_config.crs
    boundary = gpd.GeoDataFrame(geometry=[box(440_000, 4_630_000, 441_000, 4_631_000)], crs=crs)
    events = _events_at(
        [(440_100, 4_630_100), (440_100, 4_630_100), (999_999, 4_630_100)],
        ["2014-03-04", "2014-03-12", "2014-03-12"],
        crs,
    )

    grid, panel = build_crime_history(small_config, events, boundary)

    assert grid.n_cells == 25
    assert panel["week_start"].min() == pd.Timestamp("2014-03-03")
    assert panel["week_start"].max() == pd.Timestamp("2014-06-23")
    assert set(panel["split"]) == {"train"}
    assert panel["y"].sum() == 2
    assert panel["n_events"].sum() == 2

    cell = panel[panel["cell_id"] == grid.locate(np.array([440_100]), np.array([4_630_100]))[0]]
    cell = cell.set_index("week_start")
    assert cell.loc["2014-03-03", "y"] == 1
    assert cell.loc["2014-03-03", "lag_1w"] == 0
    assert cell.loc["2014-03-10", "lag_1w"] == 1
    assert cell.loc["2014-03-17", "lag_4w"] == 2


def test_build_rejects_too_short_history(small_config):
    cfg = replace(small_config, history=replace(small_config.history, lag_weeks=(52,)))
    boundary = gpd.GeoDataFrame(geometry=[box(0, 0, 400, 400)], crs=cfg.crs)
    with pytest.raises(ValueError, match="history"):
        build_crime_history(cfg, _events_at([(100, 100)], ["2014-03-04"], cfg.crs), boundary)
