from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from crime_xai.config import DataConfig, LicenseSpec, load_data_config
from crime_xai.features.poi import write_cell_features

log = logging.getLogger(__name__)

COLUMNS = [
    "id",
    "account_number",
    "site_number",
    "license_description",
    "business_activity",
    "license_start_date",
    "expiration_date",
    "license_status",
    "license_status_change_date",
    "latitude",
    "longitude",
]
# AAC: cancelled, REV: revoked. Either one ends the license from its status change date.
ENDED = ("AAC", "REV")


def licenses_path(cfg: DataConfig) -> Path:
    return cfg.paths.raw / cfg.licenses.file


def features_path(cfg: DataConfig) -> Path:
    return cfg.paths.interim / f"licenses_{int(cfg.cell_size_m)}m.parquet"


def in_force(licenses: pd.DataFrame, day: pd.Timestamp) -> pd.Series:
    start = pd.to_datetime(licenses["license_start_date"], errors="coerce")
    end = pd.to_datetime(licenses["expiration_date"], errors="coerce")
    changed = pd.to_datetime(licenses["license_status_change_date"], errors="coerce")
    ended = licenses["license_status"].isin(ENDED) & (changed <= day)
    return (start <= day) & (end > day) & ~ended


def matches(licenses: pd.DataFrame, rule: dict[str, tuple[str, ...]]) -> pd.Series:
    """License type in the rule's descriptions and, if the rule lists activities, at least one
    of the license's activities (joined by " | ") starting with one of them."""
    hit = licenses["license_description"].isin(rule["license_description"])
    if "business_activity" in rule:
        activities = licenses["business_activity"].fillna("").str.split(" | ", regex=False)
        prefixes = rule["business_activity"]
        hit &= activities.map(lambda acts: any(a.startswith(prefixes) for a in acts))
    return hit


def license_points(licenses: pd.DataFrame, spec: LicenseSpec) -> pd.DataFrame:
    """One point per business site and class among licenses in force on `spec.snapshot`.
    Each renewal is its own row, so a site can appear several times."""
    licenses = licenses.drop_duplicates("id")
    licenses = licenses[in_force(licenses, pd.Timestamp(spec.snapshot))]
    licenses = licenses.dropna(subset=["latitude", "longitude"])
    parts = []
    for name, rule in spec.classes.items():
        hit = licenses[matches(licenses, rule)].drop_duplicates(["account_number", "site_number"])
        parts.append(
            pd.DataFrame(
                {
                    "class": name,
                    "lon": hit["longitude"].astype(float),
                    "lat": hit["latitude"].astype(float),
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def run(cfg: DataConfig) -> Path:
    licenses = pd.read_csv(licenses_path(cfg), usecols=COLUMNS, dtype=str)
    points = license_points(licenses, cfg.licenses)
    return write_cell_features(cfg, points, cfg.licenses, features_path(cfg))


def main() -> None:
    parser = argparse.ArgumentParser(description="Business-license point features per grid cell.")
    parser.add_argument("--config", default="configs/data.yaml")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    run(load_data_config(args.config))


if __name__ == "__main__":
    main()
