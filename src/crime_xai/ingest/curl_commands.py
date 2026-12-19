"""Print curl commands that fetch the raw files on a machine with portal access.

Copy the downloaded files into data/raw; the ingest modules then import them instead of
downloading.
"""

from __future__ import annotations

import argparse
import shlex

from crime_xai.config import DataConfig, load_data_config
from crime_xai.ingest import chicago_boundary, chicago_crime


def curl_commands(cfg: DataConfig) -> list[str]:
    targets = [
        (chicago_crime.raw_csv_path(cfg).name, chicago_crime.export_url(cfg)),
        (chicago_boundary.boundary_path(cfg).name, cfg.boundary_url),
    ]
    return [f"curl -fL --retry 3 -o {name} {shlex.quote(url)}" for name, url in targets]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data.yaml")
    args = parser.parse_args()
    print("\n".join(curl_commands(load_data_config(args.config))))


if __name__ == "__main__":
    main()
