"""Print curl commands that fetch the raw files on a machine with portal access.

Copy the downloaded files into data/raw; the ingest modules then import them instead of
downloading.
"""

from __future__ import annotations

import argparse
import shlex
from pathlib import Path
from urllib.parse import urlparse

from crime_xai.config import DataConfig, load_data_config
from crime_xai.features import landuse, temporal
from crime_xai.ingest import chicago_boundary, chicago_crime


def _by_name(cfg: DataConfig, url: str) -> Path:
    return cfg.paths.raw / Path(urlparse(url).path).name


def curl_commands(cfg: DataConfig, windows: bool = False) -> list[str]:
    targets = [
        (chicago_crime.raw_csv_path(cfg), chicago_crime.export_url(cfg)),
        (chicago_boundary.boundary_path(cfg), cfg.boundary_url),
        (landuse.landuse_path(cfg), cfg.landuse.url),
        *temporal.gsod_files(cfg).items(),
        (temporal.ghcnd_path(cfg), cfg.weather.ghcnd_url),
        *((cfg.paths.raw / cfg.acs.file(c), cfg.acs.api_url(c)) for c in cfg.acs.counties),
        (_by_name(cfg, cfg.acs.block_groups_url), cfg.acs.block_groups_url),
        (_by_name(cfg, cfg.osm_url), cfg.osm_url),
        (_by_name(cfg, cfg.smart_location_url), cfg.smart_location_url),
    ]
    # PowerShell aliases `curl` to Invoke-WebRequest; single quotes work in both shells.
    exe = "curl.exe" if windows else "curl"
    return [
        f"{exe} -fL --retry 3 --create-dirs -o {path.relative_to(cfg.paths.raw).as_posix()} "
        f"{shlex.quote(url)}"
        for path, url in targets
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--windows", action="store_true", help="print commands for PowerShell")
    args = parser.parse_args()
    print("\n".join(curl_commands(load_data_config(args.config), windows=args.windows)))


if __name__ == "__main__":
    main()
