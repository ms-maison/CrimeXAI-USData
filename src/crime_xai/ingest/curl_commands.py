"""Print curl commands that fetch the raw files on a machine with portal access.

Copy the downloaded files into data/raw; the ingest modules then import them instead of
downloading.
"""

from __future__ import annotations

import argparse
import os
import shlex
import sys
from pathlib import Path
from urllib.parse import urlparse

from crime_xai.config import DataConfig, load_data_config
from crime_xai.features import acs, landuse, poi, temporal
from crime_xai.ingest import chicago_boundary, chicago_crime


def _by_name(cfg: DataConfig, url: str) -> Path:
    return cfg.paths.raw / Path(urlparse(url).path).name


def curl_commands(
    cfg: DataConfig, windows: bool = False, census_key: str | None = None, missing: bool = False
) -> list[str]:
    """ACS files need a Census API key and are left out without one. With `missing`, files
    already in data/raw (or unzipped next to it) are skipped."""
    acs_files = [
        (path, cfg.acs.api_url(county, census_key))
        for path, county in zip(acs.acs_paths(cfg), cfg.acs.counties, strict=True)
    ]
    targets = [
        (chicago_crime.raw_csv_path(cfg), chicago_crime.export_url(cfg)),
        (chicago_boundary.boundary_path(cfg), cfg.boundary_url),
        (landuse.landuse_path(cfg), cfg.landuse.url),
        *temporal.gsod_files(cfg).items(),
        (temporal.ghcnd_path(cfg), cfg.weather.ghcnd_url),
        *(acs_files if census_key else []),
        (acs.block_groups_path(cfg), cfg.acs.block_groups_url),
        (poi.osm_path(cfg), cfg.poi.url),
        (cfg.paths.raw / cfg.licenses.file, cfg.licenses.url),
        (_by_name(cfg, cfg.smart_location.url), cfg.smart_location.url),
    ]
    if missing:
        targets = [(p, u) for p, u in targets if not (p.exists() or p.with_suffix("").exists())]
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
    parser.add_argument("--missing", action="store_true", help="skip files already in data/raw")
    args = parser.parse_args()
    key = os.environ.get("CENSUS_API_KEY")
    if not key:
        print("# CENSUS_API_KEY is not set: ACS files left out", file=sys.stderr)
    lines = curl_commands(
        load_data_config(args.config), windows=args.windows, census_key=key, missing=args.missing
    )
    print("\n".join(lines))


if __name__ == "__main__":
    main()
