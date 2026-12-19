from __future__ import annotations

import argparse
import logging
from pathlib import Path
from urllib.parse import urlparse

import geopandas as gpd
import numpy as np

from crime_xai.config import DataConfig, load_data_config
from crime_xai.features.acs import fill_from_neighbours, interpolate
from crime_xai.features.grid import make_grid
from crime_xai.ingest.chicago_boundary import load_boundary

log = logging.getLogger(__name__)

# SLD marks values it could not compute with -99999.
NO_DATA = -99999


def sld_path(cfg: DataConfig) -> Path:
    return cfg.paths.raw / Path(urlparse(cfg.smart_location.url).path).name


def features_path(cfg: DataConfig) -> Path:
    return cfg.paths.interim / f"smart_location_{int(cfg.cell_size_m)}m.parquet"


def feature_names(cfg: DataConfig) -> list[str]:
    return list(cfg.smart_location.variables)


def read_sld(cfg: DataConfig, boundary: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Block groups of the study counties, renamed to feature names and clipped to the city."""
    spec = cfg.smart_location
    counties = ",".join(f"'{c}'" for c in cfg.acs.counties)
    zones = gpd.read_file(
        f"/vsizip/{sld_path(cfg).resolve()}/{spec.gdb}",
        # The filter only sees columns that are read.
        columns=["STATEFP", "COUNTYFP", *spec.variables.values()],
        where=f"STATEFP = '{cfg.acs.state}' AND COUNTYFP IN ({counties})",
    )
    zones = zones.rename(columns={field: name for name, field in spec.variables.items()})
    names = list(spec.variables)
    zones[names] = zones[names].astype(float).where(zones[names] > NO_DATA)
    zones = zones.to_crs(boundary.crs)
    zones["zone_area"] = zones.geometry.area
    return zones.clip(boundary, keep_geom_type=True)


def run(cfg: DataConfig) -> Path:
    boundary = load_boundary(cfg).to_crs(cfg.crs)
    grid = make_grid(boundary, cfg.cell_size_m)
    zones = read_sld(cfg, boundary)
    names = feature_names(cfg)
    est = interpolate(zones, grid.cells, [], names)
    imputed = est[names].isna()
    for name in names:
        est[name] = fill_from_neighbours(est[name].to_numpy(), grid.lookup)

    features = est[names].astype(np.float32)
    features[[f"imputed_{name}" for name in names]] = imputed.to_numpy()
    features.insert(0, "row", grid.cells["row"].to_numpy())
    features.insert(1, "col", grid.cells["col"].to_numpy())
    out = features_path(cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    features.reset_index().to_parquet(out, index=False)
    log.info(
        "%d block groups, filled from neighbours: %s -> %s",
        len(zones),
        imputed.sum().to_dict(),
        out,
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="EPA Smart Location Database features per cell.")
    parser.add_argument("--config", default="configs/data.yaml")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    run(load_data_config(args.config))


if __name__ == "__main__":
    main()
