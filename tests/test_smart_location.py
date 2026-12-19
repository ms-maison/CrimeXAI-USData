from __future__ import annotations

import dataclasses
import zipfile

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import box

from crime_xai.config import load_data_config
from crime_xai.features.smart_location import read_sld


def test_read_sld_keeps_study_counties_and_drops_no_data(tmp_path):
    zones = gpd.GeoDataFrame(
        {
            "STATEFP": ["17", "17", "17"],
            "COUNTYFP": ["031", "031", "097"],
            "D3B": [120.0, -99999.0, 50.0],
            "D2A_EPHHM": [0.4, 0.6, 0.1],
        },
        geometry=[box(0, 0, 100, 100), box(100, 0, 200, 100), box(0, 100, 100, 200)],
        crs="EPSG:26916",
    )
    zones.to_file(tmp_path / "sld.gpkg")
    with zipfile.ZipFile(tmp_path / "sld.zip", "w") as zf:
        zf.write(tmp_path / "sld.gpkg", "sld.gpkg")
    cfg = load_data_config("configs/data.yaml")
    cfg = dataclasses.replace(
        cfg,
        paths=dataclasses.replace(cfg.paths, raw=tmp_path),
        smart_location=dataclasses.replace(
            cfg.smart_location, url="http://fake/sld.zip", gdb="sld.gpkg"
        ),
    )
    boundary = gpd.GeoDataFrame(geometry=[box(0, 0, 150, 200)], crs="EPSG:26916")

    out = read_sld(cfg, boundary).sort_values("landuse_mix").reset_index(drop=True)

    assert out["intersection_density"].tolist()[0] == 120.0
    assert np.isnan(out["intersection_density"].tolist()[1])
    assert out["landuse_mix"].tolist() == pytest.approx([0.4, 0.6])
    assert out["zone_area"].tolist() == pytest.approx([10_000.0, 10_000.0])
    assert out.geometry.area.tolist() == pytest.approx([10_000.0, 5_000.0])
