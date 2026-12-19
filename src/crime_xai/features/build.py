from __future__ import annotations

import argparse
import hashlib
import json
import logging
import subprocess
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import Transformer

from crime_xai.config import DataConfig, LanduseSpec, load_data_config
from crime_xai.features import acs, landuse, licenses, poi, smart_location, temporal
from crime_xai.features.crime_history import history_features, weekly_counts
from crime_xai.features.grid import Grid, make_grid
from crime_xai.features.weeks import (
    assign_split,
    first_week_from,
    full_weeks_until,
    week_index,
    week_origin,
    week_starts,
)
from crime_xai.ingest import chicago_boundary, chicago_crime

log = logging.getLogger(__name__)


def to_panel(
    features: dict[str, np.ndarray],
    counts: np.ndarray,
    first_week: int,
    origin: pd.Timestamp,
    splits: dict[str, tuple[int, int]],
) -> pd.DataFrame:
    n_cells, n_weeks = counts.shape
    weeks = np.arange(first_week, n_weeks)
    starts = week_starts(origin, n_weeks)[weeks]
    panel = pd.DataFrame(
        {
            "cell_id": np.repeat(np.arange(n_cells, dtype=np.int32), len(weeks)),
            "week": np.tile(weeks.astype(np.int16), n_cells),
            "week_start": np.tile(starts, n_cells),
        }
    )
    panel["split"] = assign_split(panel["week_start"].dt.year.to_numpy(), splits)
    panel["n_events"] = counts[:, first_week:].ravel().astype(np.int16)
    panel["y"] = (panel["n_events"] > 0).astype(np.int8)
    for name, values in features.items():
        panel[name] = values[:, first_week:].ravel().astype(np.float32)
    return panel


def build_crime_history(
    cfg: DataConfig, events: pd.DataFrame, boundary: gpd.GeoDataFrame
) -> tuple[Grid, pd.DataFrame]:
    events = events[events["location_group"].isin(cfg.crime.target_groups)]
    grid = make_grid(boundary.to_crs(cfg.crs), cfg.cell_size_m)
    to_xy = Transformer.from_crs("EPSG:4326", cfg.crs, always_xy=True)
    x, y = to_xy.transform(events["longitude"].to_numpy(), events["latitude"].to_numpy())
    cell_ids = grid.locate(x, y)

    origin = week_origin(cfg.period.history_start)
    n_weeks = full_weeks_until(origin, cfg.period.end)
    first_week = first_week_from(origin, cfg.period.start)
    if first_week < cfg.history.max_lookback:
        raise ValueError(
            f"history_start leaves {first_week} weeks of history, "
            f"features need {cfg.history.max_lookback}"
        )

    weeks = week_index(events["date"], origin)
    counts = weekly_counts(cell_ids, weeks, grid.n_cells, n_weeks)
    log.info(
        "target %s: %d cells, %d weeks, %d of %d events located in the grid",
        cfg.crime.target_name,
        grid.n_cells,
        n_weeks,
        int(counts.sum()),
        len(events),
    )
    features = history_features(counts, grid.lookup, cfg.history)
    return grid, to_panel(features, counts, first_week, origin, cfg.splits)


def check_same_grid(table: pd.DataFrame, grid: Grid, module: str) -> None:
    same = (
        len(table) == grid.n_cells
        and (table[["row", "col"]].to_numpy() == grid.cells[["row", "col"]].to_numpy()).all()
    )
    if not same:
        raise ValueError(f"cell table belongs to another grid; rerun {module}")


def attach_landuse(
    panel: pd.DataFrame, grid: Grid, shares: pd.DataFrame, spec: LanduseSpec
) -> tuple[pd.DataFrame, pd.Series]:
    """Keep residential cells and add `city_share` and `lu_<class>` shares; history features stay
    computed on the full grid so near-repeat counts still see neighbouring non-residential cells."""
    check_same_grid(shares, grid, "crime_xai.features.landuse")
    keep = landuse.residential_share(shares, spec) >= spec.min_residential_share
    columns = ["city_share", *spec.classes]
    lu = (
        shares.assign(city_share=grid.cells["city_share"].to_numpy())
        .loc[keep, ["cell_id", *columns]]
        .astype({name: np.float32 for name in columns})
        .rename(columns={name: f"lu_{name}" for name in spec.classes})
    )
    return panel.merge(lu, on="cell_id", how="inner"), keep


def attach_cells(
    panel: pd.DataFrame, grid: Grid, table: pd.DataFrame, columns: list[str], module: str
) -> pd.DataFrame:
    check_same_grid(table, grid, module)
    return panel.merge(
        table[["cell_id", *columns]], on="cell_id", how="left", validate="many_to_one"
    )


def sha256sum(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def code_version() -> str | None:
    try:
        out = subprocess.run(
            ["git", "describe", "--always", "--dirty"], capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip()


def panel_summary(panel: pd.DataFrame, cfg: DataConfig, n_grid_cells: int) -> dict:
    return {
        "target_groups": list(cfg.crime.target_groups),
        "rows": len(panel),
        "cells": int(panel["cell_id"].nunique()),
        "grid_cells": n_grid_cells,
        "weeks": [str(panel["week_start"].min().date()), str(panel["week_start"].max().date())],
        "splits": {name: list(years) for name, years in cfg.splits.items()},
        "positive_rate": panel.groupby("split")["y"].mean().round(5).to_dict(),
        "cell_size_m": cfg.cell_size_m,
        "crs": cfg.crs,
        "min_residential_share": cfg.landuse.min_residential_share,
        "columns": {name: str(dtype) for name, dtype in panel.dtypes.items()},
    }


def update_manifest(path: Path, file: Path, summary: dict) -> None:
    """One entry per output file; dataset versions are kept by Kaggle, not in file names."""
    manifest = json.loads(path.read_text()) if path.exists() else {"files": {}}
    manifest["files"][file.name] = {
        **summary,
        "sha256": sha256sum(file),
        "code_version": code_version(),
        "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    manifest["files"] = dict(sorted(manifest["files"].items()))
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")


def run(cfg: DataConfig) -> Path:
    events = pd.read_parquet(chicago_crime.clean_path(cfg))
    boundary = chicago_boundary.load_boundary(cfg)
    grid, panel = build_crime_history(cfg, events, boundary)
    shares = pd.read_parquet(landuse.shares_path(cfg))
    panel, keep = attach_landuse(panel, grid, shares, cfg.landuse)
    weeks = temporal.time_features(cfg, temporal.load_daily_weather(cfg))
    panel = panel.merge(weeks, on="week", how="left", validate="many_to_one")
    cell_tables = [
        (acs.features_path(cfg), acs.FEATURES, "crime_xai.features.acs"),
        (poi.features_path(cfg), poi.feature_names(cfg.poi), "crime_xai.features.poi"),
        (
            licenses.features_path(cfg),
            poi.feature_names(cfg.licenses),
            "crime_xai.features.licenses",
        ),
        (
            smart_location.features_path(cfg),
            smart_location.feature_names(cfg),
            "crime_xai.features.smart_location",
        ),
    ]
    for path, columns, module in cell_tables:
        panel = attach_cells(panel, grid, pd.read_parquet(path), columns, module)
    gaps = panel.columns[panel.isna().any()]
    if len(gaps):
        raise ValueError(f"panel has missing values in {list(gaps)}")

    cfg.paths.processed.mkdir(parents=True, exist_ok=True)
    cells = grid.cells.merge(shares.drop(columns=["row", "col"]), on="cell_id").assign(kept=keep)
    cells.to_parquet(cfg.paths.processed / f"grid_{int(cfg.cell_size_m)}m.parquet")
    out = cfg.paths.processed / f"panel_{cfg.crime.target_name}.parquet"
    panel.to_parquet(out, index=False)
    update_manifest(
        cfg.paths.processed / "manifest.json", out, panel_summary(panel, cfg, grid.n_cells)
    )
    log.info(
        "kept %d of %d cells; panel %s, positive rate by split: %s",
        int(keep.sum()),
        grid.n_cells,
        panel.shape,
        panel.groupby("split")["y"].mean().round(4).to_dict(),
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the grid and crime-history panel.")
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument(
        "--target-groups", nargs="+", help="override crime.target_groups, e.g. dwelling garage"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    cfg = load_data_config(args.config)
    if args.target_groups:
        cfg = replace(cfg, crime=replace(cfg.crime, target_groups=tuple(args.target_groups)))
    run(cfg)


if __name__ == "__main__":
    main()
