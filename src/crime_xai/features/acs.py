from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from urllib.parse import urlparse

import geopandas as gpd
import numpy as np
import pandas as pd

from crime_xai.config import AcsSpec, DataConfig, load_data_config
from crime_xai.features.grid import make_grid
from crime_xai.ingest.chicago_boundary import load_boundary

log = logging.getLogger(__name__)

FEATURES = ["pop_density", "median_income", "unemployment", "renter_share", "vacancy", "diversity"]


def acs_paths(cfg: DataConfig) -> list[Path]:
    return [cfg.paths.raw / cfg.acs.file(county) for county in cfg.acs.counties]


def block_groups_path(cfg: DataConfig) -> Path:
    return cfg.paths.raw / Path(urlparse(cfg.acs.block_groups_url).path).name


def features_path(cfg: DataConfig) -> Path:
    return cfg.paths.interim / f"acs_{int(cfg.cell_size_m)}m.parquet"


def read_acs(paths: list[Path], spec: AcsSpec) -> pd.DataFrame:
    """Estimates by GEO_ID with config names as columns. Negative values are Census codes for
    estimates that could not be computed and become NaN."""
    frames = []
    for path in paths:
        try:
            rows = json.loads(path.read_text())
        except json.JSONDecodeError as err:
            raise ValueError(
                f"{path} is not JSON; the Census API key was probably rejected"
            ) from err
        frames.append(pd.DataFrame(rows[1:], columns=rows[0]))
    raw = pd.concat(frames, ignore_index=True).set_index("GEO_ID")
    values = raw[list(spec.variables.values())].astype(float)
    values.columns = list(spec.variables)
    return values.where(values >= 0)


def read_block_groups(
    path: Path, acs: pd.DataFrame, boundary: gpd.GeoDataFrame
) -> gpd.GeoDataFrame:
    """Block groups with their estimates, clipped to the boundary. `zone_area` keeps the area
    before clipping, so counts are split by the share of each block group inside the city."""
    zones = gpd.read_file(path, columns=["AFFGEOID"]).to_crs(boundary.crs)
    zones = zones.merge(acs, left_on="AFFGEOID", right_index=True, how="inner")
    zones["zone_area"] = zones.geometry.area
    return zones.clip(boundary, keep_geom_type=True)


def interpolate(
    zones: gpd.GeoDataFrame,
    cells: gpd.GeoDataFrame,
    extensive: list[str],
    intensive: list[str],
) -> pd.DataFrame:
    """Areal interpolation as in tobler.area_interpolate: counts are split by area share of the
    zone, intensive values are averaged weighted by overlap area, ignoring NaN."""
    pieces = gpd.overlay(
        zones[[*extensive, *intensive, "zone_area", "geometry"]],
        cells[["cell_id", "geometry"]],
        how="intersection",
        keep_geom_type=True,
    )
    area = pieces.geometry.area
    by_cell = pieces["cell_id"]
    out = pieces[extensive].mul(area / pieces["zone_area"], axis=0).groupby(by_cell).sum()
    for name in intensive:
        valid = pieces[name].notna()
        weight = area.where(valid, 0.0)
        total = (pieces[name].fillna(0.0) * weight).groupby(by_cell).sum()
        out[name] = total / weight.groupby(by_cell).sum().replace(0.0, np.nan)
    out = out.reindex(cells["cell_id"].to_numpy())
    out[extensive] = out[extensive].fillna(0.0)
    out.index.name = "cell_id"
    return out


def fill_from_neighbours(values: np.ndarray, lookup: np.ndarray) -> np.ndarray:
    """Fill NaN with the mean of the 8 neighbouring cells, repeating until nothing changes."""
    out = values.astype(float).copy()
    rows, cols = np.nonzero(lookup >= 0)
    ids = lookup[rows, cols]
    n_rows, n_cols = lookup.shape
    shifts = [(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if (dr, dc) != (0, 0)]
    while True:
        missing = np.isnan(out[ids])
        if not missing.any():
            return out
        image = np.full((n_rows + 2, n_cols + 2), np.nan)
        image[rows + 1, cols + 1] = out[ids]
        stack = np.stack(
            [image[1 + dr : 1 + dr + n_rows, 1 + dc : 1 + dc + n_cols] for dr, dc in shifts]
        )
        count = np.isfinite(stack).sum(axis=0)[rows, cols]
        total = np.nansum(stack, axis=0)[rows, cols]
        update = missing & (count > 0)
        if not update.any():
            return out
        out[ids[update]] = total[update] / count[update]


def _ratio(num: pd.Series, den: pd.Series) -> pd.Series:
    return num / den.where(den > 0)


def cell_features(est: pd.DataFrame, spec: AcsSpec, cell_area_km2: float) -> pd.DataFrame:
    groups = est[list(spec.race_groups)]
    shares = groups.div(groups.sum(axis=1).where(lambda s: s > 0), axis=0)
    return pd.DataFrame(
        {
            "pop_density": est["population"] / cell_area_km2,
            "median_income": est["median_income"],
            "unemployment": _ratio(est["unemployed"], est["labor_force"]),
            "renter_share": _ratio(est["renter_units"], est["occupied_units"]),
            "vacancy": _ratio(est["vacant_units"], est["housing_units"]),
            "diversity": 1 - (shares**2).sum(axis=1, min_count=1),
        },
        index=est.index,
    )[FEATURES]


def run(cfg: DataConfig) -> Path:
    boundary = load_boundary(cfg).to_crs(cfg.crs)
    grid = make_grid(boundary, cfg.cell_size_m)
    acs = read_acs(acs_paths(cfg), cfg.acs)
    zones = read_block_groups(block_groups_path(cfg), acs, boundary)
    counts = [name for name in cfg.acs.variables if name != "median_income"]
    est = interpolate(zones, grid.cells, counts, ["median_income"])
    imputed = est["median_income"].isna().to_numpy()
    est["median_income"] = fill_from_neighbours(est["median_income"].to_numpy(), grid.lookup)

    features = cell_features(est, cfg.acs, (cfg.cell_size_m / 1000) ** 2).astype(np.float32)
    features.insert(0, "row", grid.cells["row"].to_numpy())
    features.insert(1, "col", grid.cells["col"].to_numpy())
    features["imputed_median_income"] = imputed
    out = features_path(cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    features.reset_index().to_parquet(out, index=False)
    log.info(
        "%d block groups, population %.0f in the grid, median income filled from neighbours "
        "in %d cells -> %s",
        len(zones),
        est["population"].sum(),
        int(imputed.sum()),
        out,
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="ACS block-group estimates per grid cell.")
    parser.add_argument("--config", default="configs/data.yaml")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    run(load_data_config(args.config))


if __name__ == "__main__":
    main()
