from __future__ import annotations

import hashlib
import json
from dataclasses import replace

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from crime_xai.config import LanduseSpec
from crime_xai.features.build import attach_landuse, update_manifest
from crime_xai.features.grid import make_grid
from crime_xai.features.landuse import cell_shares, classify, read_landuse, residential_share
from crime_xai.ingest.curl_commands import curl_commands

CRS = "EPSG:26916"
SPEC = LanduseSpec(
    url="http://fake",
    file="lu.zip",
    code_field="LANDUSE",
    classes={"res": ("1111", "1130"), "com": ("1220",), "other": ("6000",)},
    residential_classes=("res",),
    min_residential_share=0.05,
)


@pytest.fixture
def grid():
    return make_grid(gpd.GeoDataFrame(geometry=[box(0, 0, 400, 400)], crs=CRS), 200)


def test_classify_maps_codes_and_strips_whitespace():
    out = classify(pd.Series(["1111", " 1130", "1220"]), SPEC)
    assert out.tolist() == ["res", "res", "com"]


def test_classify_rejects_unmapped_codes():
    with pytest.raises(ValueError, match="1999"):
        classify(pd.Series(["1111", "1999"]), SPEC)


def test_spec_rejects_code_in_two_classes():
    with pytest.raises(ValueError, match="more than one class"):
        replace(SPEC, classes={"a": ("1111",), "b": ("1111",)})


def test_cell_shares_split_polygons_by_cell_area(grid):
    landuse = gpd.GeoDataFrame(
        {"class": ["res", "com"]},
        geometry=[box(0, 0, 200, 100), box(100, 100, 300, 200)],
        crs=CRS,
    )
    shares = cell_shares(grid.cells, landuse, ["res", "com", "other"], 200**2).set_index("cell_id")
    c00, c01 = grid.lookup[0, 0], grid.lookup[0, 1]
    assert shares.loc[c00, "res"] == pytest.approx(0.5)
    assert shares.loc[c00, "com"] == pytest.approx(0.25)
    assert shares.loc[c01, "com"] == pytest.approx(0.25)
    assert shares["other"].eq(0).all()
    assert len(shares) == grid.n_cells


def test_read_landuse_drops_land_outside_boundary(tmp_path):
    path = tmp_path / "lu.gpkg"
    gpd.GeoDataFrame(
        {"LANDUSE": ["1111", "1220"]},
        geometry=[box(-100, 0, 100, 200), box(500, 500, 600, 600)],
        crs=CRS,
    ).to_file(path)
    boundary = gpd.GeoDataFrame(geometry=[box(0, 0, 400, 400)], crs=CRS)

    out = read_landuse(path, boundary, SPEC)

    assert out["class"].tolist() == ["res"]
    assert out.geometry.area.sum() == pytest.approx(100 * 200)


def _shares_for(grid, res_values):
    return pd.DataFrame(
        {
            "cell_id": grid.cells["cell_id"],
            "row": grid.cells["row"],
            "col": grid.cells["col"],
            "res": res_values,
            "com": 0.1,
            "other": 0.0,
        }
    )


def test_attach_landuse_keeps_cells_at_threshold_and_adds_shares(grid):
    shares = _shares_for(grid, [0.0, 0.049, 0.05, 0.6])
    panel = pd.DataFrame({"cell_id": np.repeat(grid.cells["cell_id"], 2), "y": 0})

    out, keep = attach_landuse(panel, grid, shares, SPEC)

    assert keep.tolist() == [False, False, True, True]
    assert sorted(out["cell_id"].unique()) == [2, 3]
    assert len(out) == 4
    assert {"city_share", "lu_res", "lu_com", "lu_other"} <= set(out.columns)
    assert residential_share(shares, SPEC).iloc[3] == pytest.approx(0.6)


def test_attach_landuse_rejects_shares_from_another_grid(grid):
    shares = _shares_for(grid, [0.5] * 4).assign(col=lambda d: d["col"] + 1)
    with pytest.raises(ValueError, match="another grid"):
        attach_landuse(pd.DataFrame({"cell_id": [0]}), grid, shares, SPEC)


def test_curl_commands_for_windows_use_curl_exe_and_raw_relative_paths(data_config):
    lines = curl_commands(data_config, windows=True)
    assert all(line.startswith("curl.exe -fL --retry 3 --create-dirs -o ") for line in lines)
    assert any(" -o cmap_lui2015/lui2015_3435.zip " in line for line in lines)


def test_update_manifest_keeps_other_files_and_hashes_output(tmp_path):
    manifest = tmp_path / "manifest.json"
    for name in ["panel_dwelling.parquet", "panel_dwelling+garage.parquet"]:
        (tmp_path / name).write_bytes(name.encode())
        update_manifest(manifest, tmp_path / name, {"rows": 1})
    (tmp_path / "panel_dwelling.parquet").write_bytes(b"rebuilt")
    update_manifest(manifest, tmp_path / "panel_dwelling.parquet", {"rows": 2})

    files = json.loads(manifest.read_text())["files"]
    assert sorted(files) == ["panel_dwelling+garage.parquet", "panel_dwelling.parquet"]
    assert files["panel_dwelling.parquet"]["rows"] == 2
    assert files["panel_dwelling.parquet"]["sha256"] == hashlib.sha256(b"rebuilt").hexdigest()
