from __future__ import annotations

import argparse
import logging
from pathlib import Path

import requests

from crime_xai.config import DataConfig, load_data_config

log = logging.getLogger(__name__)


def boundary_path(cfg: DataConfig) -> Path:
    return cfg.paths.raw / "chicago_boundary.geojson"


def run(cfg: DataConfig, force: bool = False, timeout: float = 120.0) -> Path:
    out = boundary_path(cfg)
    if out.exists() and not force:
        return out
    resp = requests.get(cfg.boundary_url, timeout=timeout)
    resp.raise_for_status()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(resp.content)
    log.info("saved city boundary to %s", out)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the Chicago city boundary.")
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    run(load_data_config(args.config), force=args.force)


if __name__ == "__main__":
    main()
