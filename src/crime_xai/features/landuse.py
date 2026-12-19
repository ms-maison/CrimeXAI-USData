from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pyogrio
import shapely

from crime_xai.config import DataConfig, LanduseSpec, load_data_config
from crime_xai.features.grid import make_grid
from crime_xai.ingest.chicago_boundary import load_boundary

log = logging.getLogger(__name__)


def landuse_path(cfg: DataConfig) -> Path:
    return cfg.paths.raw / cfg.landuse.file


def shares_path(cfg: DataConfig) -> Path:
    return cfg.paths.interim / f"landuse_shares_{int(cfg.cell_size_m)}m.parquet"


def classify(codes: pd.Series, spec: LanduseSpec) -> pd.Series:
    codes = codes.astype(str).str.strip()
    classes = codes.map(spec.class_of)
    unknown = sorted(codes[classes.isna()].unique())
    if unknown:
        raise ValueError(f"land-use codes without a class: {unknown}")
    return classes


def cell_shares(
    cells: gpd.GeoDataFrame,
    landuse: gpd.GeoDataFrame,
    class_names: Sequence[str],
    cell_area: float,
) -> pd.DataFrame:
    """Fraction of each cell's full area covered by each class; `landuse` needs a `class` column."""
    pieces = gpd.overlay(
        landuse[["class", "geometry"]],
        cells[["cell_id", "geometry"]],
        how="intersection",
        keep_geom_type=True,
    )
    area = pieces.geometry.area / cell_area
    shares = area.groupby([pieces["cell_id"], pieces["class"]]).sum().unstack(fill_value=0.0)
    shares = shares.reindex(
        index=cells["cell_id"].to_numpy(), columns=list(class_names), fill_value=0.0
    )
    shares.index.name = "cell_id"
    shares.columns.name = None
    return shares.reset_index()


def residential_share(shares: pd.DataFrame, spec: LanduseSpec) -> pd.Series:
    return shares[list(spec.residential_classes)].sum(axis=1)


def read_landuse(path: Path, boundary: gpd.GeoDataFrame, spec: LanduseSpec) -> gpd.GeoDataFrame:
    """Land use inside the boundary only: edge cells also cover suburbs, where no crime is
    recorded, so their land must not count towards the cell's shares."""
    file_crs = pyogrio.read_info(path)["crs"]
    bbox = tuple(boundary.to_crs(file_crs).total_bounds)
    landuse = gpd.read_file(path, bbox=bbox, columns=[spec.code_field]).to_crs(boundary.crs)
    invalid = ~landuse.geometry.is_valid
    landuse.loc[invalid, "geometry"] = shapely.make_valid(landuse.geometry[invalid].to_numpy())
    landuse = landuse.clip(boundary, keep_geom_type=True)
    landuse["class"] = classify(landuse[spec.code_field], spec)
    log.info("%d land-use polygons in the study area (%d repaired)", len(landuse), invalid.sum())
    return landuse


def run(cfg: DataConfig) -> Path:
    boundary = load_boundary(cfg).to_crs(cfg.crs)
    grid = make_grid(boundary, cfg.cell_size_m)
    landuse = read_landuse(landuse_path(cfg), boundary, cfg.landuse)
    shares = cell_shares(grid.cells, landuse, list(cfg.landuse.classes), cfg.cell_size_m**2)
    shares.insert(1, "row", grid.cells["row"].to_numpy())
    shares.insert(2, "col", grid.cells["col"].to_numpy())

    out = shares_path(cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    shares.to_parquet(out, index=False)
    res = residential_share(shares, cfg.landuse)
    log.info(
        "%d of %d cells have >= %.0f%% residential land -> %s",
        int((res >= cfg.landuse.min_residential_share).sum()),
        len(shares),
        100 * cfg.landuse.min_residential_share,
        out,
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Land-use class shares per grid cell.")
    parser.add_argument("--config", default="configs/data.yaml")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    run(load_data_config(args.config))


if __name__ == "__main__":
    main()
