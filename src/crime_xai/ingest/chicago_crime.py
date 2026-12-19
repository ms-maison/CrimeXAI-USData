from __future__ import annotations

import argparse
import io
import logging
import os
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

from crime_xai.config import DataConfig, load_data_config

log = logging.getLogger(__name__)

SODA_URL = "https://data.cityofchicago.org/resource/{dataset_id}.csv"
COLUMNS = (
    "id",
    "case_number",
    "date",
    "primary_type",
    "description",
    "location_description",
    "latitude",
    "longitude",
)
OUTPUT_COLUMNS = ["id", "date", "location_description", "latitude", "longitude"]


def soql_params(primary_type: str, start: date, end: date) -> dict[str, str]:
    end_exclusive = end + timedelta(days=1)
    return {
        "$select": ",".join(COLUMNS),
        "$where": (
            f"primary_type = '{primary_type}' "
            f"AND date >= '{start.isoformat()}T00:00:00' "
            f"AND date < '{end_exclusive.isoformat()}T00:00:00'"
        ),
        "$order": "id",
    }


def fetch_paged(
    session: requests.Session,
    url: str,
    params: dict[str, str],
    page_size: int = 50_000,
    timeout: float = 120.0,
) -> pd.DataFrame:
    headers = {}
    if token := os.environ.get("SOCRATA_APP_TOKEN"):
        headers["X-App-Token"] = token

    pages = []
    offset = 0
    while True:
        resp = session.get(
            url,
            params={**params, "$limit": page_size, "$offset": offset},
            headers=headers,
            timeout=timeout,
        )
        resp.raise_for_status()
        page = pd.read_csv(io.StringIO(resp.text), dtype=str)
        pages.append(page)
        log.info("fetched %d rows at offset %d", len(page), offset)
        if len(page) < page_size:
            break
        offset += page_size
    return pd.concat(pages, ignore_index=True)


def normalize_label(values: pd.Series) -> pd.Series:
    return values.fillna("").str.upper().str.replace(r"\s+", " ", regex=True).str.strip()


def clean_burglary(
    raw: pd.DataFrame,
    primary_type: str,
    residential_locations: tuple[str, ...],
    start: date,
    end: date,
) -> pd.DataFrame:
    df = raw.assign(
        date=pd.to_datetime(raw["date"], format="ISO8601"),
        latitude=pd.to_numeric(raw["latitude"], errors="coerce"),
        longitude=pd.to_numeric(raw["longitude"], errors="coerce"),
        primary_type=normalize_label(raw["primary_type"]),
        location_description=normalize_label(raw["location_description"]),
    )
    allowed = set(normalize_label(pd.Series(residential_locations)))
    in_period = (df["date"] >= pd.Timestamp(start)) & (
        df["date"] < pd.Timestamp(end) + pd.Timedelta(days=1)
    )
    keep = (
        (df["primary_type"] == primary_type.upper())
        & df["location_description"].isin(allowed)
        & in_period
        & df["latitude"].notna()
        & df["longitude"].notna()
    )
    return (
        df.loc[keep, OUTPUT_COLUMNS]
        .drop_duplicates("id")
        .sort_values(["date", "id"])
        .reset_index(drop=True)
    )


def raw_path(cfg: DataConfig) -> Path:
    p = cfg.period
    return cfg.paths.raw / f"chicago_burglary_{p.history_start:%Y%m%d}_{p.end:%Y%m%d}.parquet"


def clean_path(cfg: DataConfig) -> Path:
    return cfg.paths.interim / "burglary_residential.parquet"


def run(cfg: DataConfig, force: bool = False) -> Path:
    raw_file = raw_path(cfg)
    if force or not raw_file.exists():
        params = soql_params(cfg.crime.primary_type, cfg.period.history_start, cfg.period.end)
        with requests.Session() as session:
            raw = fetch_paged(session, SODA_URL.format(dataset_id=cfg.crime.dataset_id), params)
        raw_file.parent.mkdir(parents=True, exist_ok=True)
        raw.to_parquet(raw_file, index=False)
        log.info("saved %d raw rows to %s", len(raw), raw_file)
    raw = pd.read_parquet(raw_file)

    events = clean_burglary(
        raw,
        cfg.crime.primary_type,
        cfg.crime.residential_locations,
        cfg.period.history_start,
        cfg.period.end,
    )
    out = clean_path(cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    events.to_parquet(out, index=False)
    log.info("kept %d of %d rows as residential burglary -> %s", len(events), len(raw), out)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and clean Chicago burglary records.")
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--force", action="store_true", help="re-download even if cached")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    run(load_data_config(args.config), force=args.force)


if __name__ == "__main__":
    main()
