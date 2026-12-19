from __future__ import annotations

import zipfile
from dataclasses import replace
from pathlib import Path

import geopandas as gpd
import pytest
from shapely.geometry import box

from crime_xai.config import Paths
from crime_xai.ingest.chicago_boundary import boundary_path, load_boundary


@pytest.fixture
def cfg_empty_raw(data_config, tmp_path):
    cfg = replace(data_config, paths=Paths(tmp_path / "raw", tmp_path / "i", tmp_path / "p"))
    cfg.paths.raw.mkdir()
    return cfg


def _write_places_shapefile(folder: Path) -> None:
    folder.mkdir(parents=True)
    places = gpd.GeoDataFrame(
        {"GEOID": ["1714000", "1714351"], "NAME": ["Chicago", "Cicero"]},
        geometry=[box(-87.9, 41.6, -87.5, 42.0), box(-87.8, 41.8, -87.7, 41.9)],
        crs="EPSG:4269",
    )
    places.to_file(folder / "cb_2019_17_place_500k.shp")


@pytest.fixture
def cfg_with_places(cfg_empty_raw, tmp_path):
    shp_dir = tmp_path / "shp"
    _write_places_shapefile(shp_dir)
    with zipfile.ZipFile(boundary_path(cfg_empty_raw), "w") as zf:
        for f in shp_dir.iterdir():
            zf.write(f, f.name)
    return cfg_empty_raw


def test_boundary_path_uses_downloaded_file_name(data_config):
    assert boundary_path(data_config).name == "cb_2019_17_place_500k.zip"


def test_load_boundary_selects_configured_place(cfg_with_places):
    city = load_boundary(cfg_with_places)
    assert city["NAME"].tolist() == ["Chicago"]
    assert city.crs.to_epsg() == 4269


def test_load_boundary_reads_extracted_folder(cfg_empty_raw):
    _write_places_shapefile(boundary_path(cfg_empty_raw).with_suffix(""))
    assert load_boundary(cfg_empty_raw)["GEOID"].tolist() == ["1714000"]


def test_load_boundary_reports_missing_file(cfg_empty_raw):
    with pytest.raises(FileNotFoundError, match="cb_2019_17_place_500k"):
        load_boundary(cfg_empty_raw)


def test_load_boundary_rejects_missing_place(cfg_with_places):
    with pytest.raises(ValueError, match="GEOID"):
        load_boundary(replace(cfg_with_places, boundary_geoid="0000000"))
