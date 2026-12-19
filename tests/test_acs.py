from __future__ import annotations

import json
from dataclasses import replace

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from crime_xai.config import AcsSpec
from crime_xai.features.acs import cell_features, fill_from_neighbours, interpolate, read_acs
from crime_xai.features.build import attach_cells
from crime_xai.features.grid import make_grid

CRS = "EPSG:26916"
SPEC = AcsSpec(
    year=2019,
    state="17",
    counties=("031",),
    variables={
        "population": "B01003_001E",
        "median_income": "B19013_001E",
        "labor_force": "B23025_003E",
        "unemployed": "B23025_005E",
        "white": "B03002_003E",
        "black": "B03002_004E",
        "occupied_units": "B25003_001E",
        "renter_units": "B25003_003E",
        "housing_units": "B25002_001E",
        "vacant_units": "B25002_003E",
    },
    race_groups=("white", "black"),
    block_groups_url="http://fake/bg.zip",
)


@pytest.fixture
def grid():
    return make_grid(gpd.GeoDataFrame(geometry=[box(0, 0, 400, 400)], crs=CRS), 200)


def test_spec_requires_named_variables():
    with pytest.raises(ValueError, match="renter_units"):
        replace(SPEC, variables={k: v for k, v in SPEC.variables.items() if k != "renter_units"})


def test_read_acs_names_columns_and_blanks_census_codes(tmp_path):
    path = tmp_path / "bg.json"
    header = ["GEO_ID", *SPEC.variables.values(), "state"]
    row = ["1500000US170310101001", *["10"] * len(SPEC.variables), "17"]
    row[2] = "-666666666"
    path.write_text(json.dumps([header, row]))

    out = read_acs([path], SPEC)

    assert list(out.columns) == list(SPEC.variables)
    assert np.isnan(out.loc["1500000US170310101001", "median_income"])
    assert out.loc["1500000US170310101001", "population"] == 10


def test_read_acs_explains_html_error_pages(tmp_path):
    path = tmp_path / "bg.json"
    path.write_text("<html><title>Invalid Key</title></html>")
    with pytest.raises(ValueError, match="API key"):
        read_acs([path], SPEC)


def test_interpolate_splits_counts_by_zone_area_and_averages_intensive(grid):
    zones = gpd.GeoDataFrame(
        {"population": [100.0, 40.0], "median_income": [50_000.0, np.nan]},
        geometry=[box(0, 0, 400, 200), box(0, 200, 400, 400)],
        crs=CRS,
    )
    zones["zone_area"] = zones.area * [2, 1]  # first zone is half outside the study area
    out = interpolate(zones, grid.cells, ["population"], ["median_income"])

    c00, c11 = grid.lookup[0, 0], grid.lookup[1, 1]
    assert out.loc[c00, "population"] == pytest.approx(25.0)
    assert out.loc[c11, "population"] == pytest.approx(20.0)
    assert out.loc[c00, "median_income"] == pytest.approx(50_000.0)
    assert np.isnan(out.loc[c11, "median_income"])


def test_fill_from_neighbours_spreads_inwards(irregular_lookup):
    values = np.arange(irregular_lookup.max() + 1, dtype=float)
    values[irregular_lookup[3, 3]] = np.nan
    values[irregular_lookup[:, 0][irregular_lookup[:, 0] >= 0]] = np.nan

    out = fill_from_neighbours(values, irregular_lookup)

    assert not np.isnan(out).any()
    ring = [
        irregular_lookup[r, c]
        for r in (2, 3, 4)
        for c in (2, 3, 4)
        if (r, c) not in {(3, 3), (2, 3)}
    ]
    assert out[irregular_lookup[3, 3]] == pytest.approx(values[ring].mean())


def test_cell_features_ratios_and_simpson_diversity():
    est = pd.DataFrame(
        {
            "population": [400.0, 0.0],
            "median_income": [60_000.0, 30_000.0],
            "labor_force": [200.0, 0.0],
            "unemployed": [20.0, 0.0],
            "white": [100.0, 0.0],
            "black": [300.0, 0.0],
            "occupied_units": [100.0, 0.0],
            "renter_units": [25.0, 0.0],
            "housing_units": [125.0, 0.0],
            "vacant_units": [25.0, 0.0],
        }
    )
    out = cell_features(est, SPEC, 0.04)
    assert out.loc[0].to_dict() == pytest.approx(
        {
            "pop_density": 10_000.0,
            "median_income": 60_000.0,
            "unemployment": 0.1,
            "renter_share": 0.25,
            "vacancy": 0.2,
            "diversity": 1 - 0.25**2 - 0.75**2,
        }
    )
    assert out.loc[1, ["unemployment", "renter_share", "vacancy", "diversity"]].isna().all()


def test_attach_cells_rejects_table_from_another_grid(grid):
    table = grid.cells[["cell_id", "row", "col"]].assign(row=lambda d: d["row"] + 1)
    with pytest.raises(ValueError, match="rerun crime_xai"):
        attach_cells(pd.DataFrame({"cell_id": [0]}), grid, table, [], "crime_xai.features.acs")
