from __future__ import annotations

import argparse
import logging
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import osmium
import osmium.filter
import pandas as pd
import shapely
from pyproj import Transformer
from scipy.spatial import cKDTree

from crime_xai.config import DataConfig, LicenseSpec, PoiSpec, load_data_config
from crime_xai.features.grid import make_grid
from crime_xai.ingest.chicago_boundary import load_boundary

log = logging.getLogger(__name__)


def osm_path(cfg: DataConfig) -> Path:
    return cfg.paths.raw / Path(urlparse(cfg.poi.url).path).name


def features_path(cfg: DataConfig) -> Path:
    return cfg.paths.interim / f"poi_{int(cfg.cell_size_m)}m.parquet"


def feature_names(spec: PoiSpec | LicenseSpec) -> list[str]:
    return [f"{kind}_{name}" for name in spec.classes for kind in ("dist", "cnt")]


def read_pois(path: Path, spec: PoiSpec) -> pd.DataFrame:
    """One row per (feature, class): tagged nodes as points, areas (closed ways and multipolygon
    relations) by their centroid. Lines are skipped."""
    wkb = osmium.geom.WKBFactory()
    rows: list[tuple[str, float, float]] = []
    n_failed = 0
    objects = (
        osmium.FileProcessor(str(path))
        .with_locations()
        .with_areas()
        .with_filter(osmium.filter.KeyFilter(*spec.keys))
    )
    for obj in objects:
        if obj.is_node():
            lon, lat = obj.location.lon, obj.location.lat
        elif obj.is_area():
            try:
                centroid = shapely.from_wkb(wkb.create_multipolygon(obj)).centroid
            except RuntimeError:
                n_failed += 1
                continue
            lon, lat = centroid.x, centroid.y
        else:
            continue
        for name in spec.match({tag.k: tag.v for tag in obj.tags}):
            rows.append((name, lon, lat))
    if n_failed:
        log.info("skipped %d areas with broken geometry", n_failed)
    return pd.DataFrame(rows, columns=["class", "lon", "lat"])


def poi_features(
    centres: np.ndarray, points: pd.DataFrame, spec: PoiSpec | LicenseSpec
) -> pd.DataFrame:
    """Distance (m) from each cell centre to the nearest POI of each class and the number of
    POIs within `radius_m`. `points` has projected `x`, `y` columns."""
    out = {}
    for name in spec.classes:
        xy = points.loc[points["class"] == name, ["x", "y"]].to_numpy()
        if len(xy) == 0:
            raise ValueError(f"no POIs of class '{name}' near the study area")
        tree = cKDTree(xy)
        out[f"dist_{name}"] = tree.query(centres)[0]
        out[f"cnt_{name}"] = tree.query_ball_point(centres, spec.radius_m, return_length=True)
    return pd.DataFrame(out)[feature_names(spec)]


def write_cell_features(
    cfg: DataConfig, points: pd.DataFrame, spec: PoiSpec | LicenseSpec, out: Path
) -> Path:
    """Project lon/lat points, keep those within `margin_m` of the city and write per-cell
    distance and count features to `out`."""
    boundary = load_boundary(cfg).to_crs(cfg.crs)
    grid = make_grid(boundary, cfg.cell_size_m)
    to_xy = Transformer.from_crs("EPSG:4326", cfg.crs, always_xy=True)
    points = points.assign(x=0.0, y=0.0)
    points["x"], points["y"] = to_xy.transform(points["lon"].to_numpy(), points["lat"].to_numpy())
    near = boundary.union_all().buffer(spec.margin_m)
    points = points[shapely.contains_xy(near, points["x"], points["y"])]

    centres = shapely.get_coordinates(grid.cells.geometry.centroid)
    features = poi_features(centres, points, spec)
    for name in spec.classes:
        features[f"dist_{name}"] = features[f"dist_{name}"].astype(np.float32)
        features[f"cnt_{name}"] = features[f"cnt_{name}"].astype(np.int16)
    table = pd.concat(
        [grid.cells[["cell_id", "row", "col"]].reset_index(drop=True), features], axis=1
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out, index=False)
    log.info("points by class: %s -> %s", points["class"].value_counts().to_dict(), out)
    return out


def run(cfg: DataConfig) -> Path:
    pois = read_pois(osm_path(cfg), cfg.poi)
    return write_cell_features(cfg, pois, cfg.poi, features_path(cfg))


def main() -> None:
    parser = argparse.ArgumentParser(description="OSM point-of-interest features per grid cell.")
    parser.add_argument("--config", default="configs/data.yaml")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    run(load_data_config(args.config))


if __name__ == "__main__":
    main()
