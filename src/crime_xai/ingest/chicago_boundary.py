from __future__ import annotations

import argparse
import logging
from pathlib import Path
from urllib.parse import urlparse

import geopandas as gpd
import requests

from crime_xai.config import DataConfig, load_data_config

log = logging.getLogger(__name__)


def boundary_path(cfg: DataConfig) -> Path:
    return cfg.paths.raw / Path(urlparse(cfg.boundary_url).path).name


def local_source(cfg: DataConfig) -> Path | None:
    """The downloaded archive, or the folder it was extracted to (macOS unzips on download)."""
    archive = boundary_path(cfg)
    for candidate in (archive, archive.with_suffix("")):
        if candidate.exists():
            return candidate
    return None


def load_boundary(cfg: DataConfig) -> gpd.GeoDataFrame:
    source = local_source(cfg)
    if source is None:
        raise FileNotFoundError(f"{boundary_path(cfg)} (or its extracted folder) not found")
    places = gpd.read_file(source)
    city = places[places["GEOID"] == cfg.boundary_geoid]
    if len(city) != 1:
        raise ValueError(f"expected one place with GEOID {cfg.boundary_geoid}, found {len(city)}")
    return city[["GEOID", "NAME", "geometry"]].reset_index(drop=True)


def run(cfg: DataConfig, force: bool = False, timeout: float = 120.0) -> Path:
    if force or local_source(cfg) is None:
        out = boundary_path(cfg)
        resp = requests.get(cfg.boundary_url, timeout=timeout)
        resp.raise_for_status()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(resp.content)
        log.info("saved boundary file to %s", out)
    city = load_boundary(cfg)
    log.info(
        "found %s (GEOID %s) in %s", city.loc[0, "NAME"], cfg.boundary_geoid, local_source(cfg)
    )
    return local_source(cfg)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the Census place boundaries.")
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    run(load_data_config(args.config), force=args.force)


if __name__ == "__main__":
    main()
