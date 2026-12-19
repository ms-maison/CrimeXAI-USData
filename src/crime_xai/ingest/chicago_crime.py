from __future__ import annotations

import argparse
import io
import logging
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

from crime_xai.config import DataConfig, load_data_config
from crime_xai.ingest.socrata import auth_headers, raise_for_status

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
OUTPUT_COLUMNS = ["id", "date", "location_description", "location_group", "latitude", "longitude"]
EXPORT_LIMIT = 2_000_000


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
    headers = auth_headers()
    pages = []
    offset = 0
    while True:
        resp = session.get(
            url,
            params={**params, "$limit": page_size, "$offset": offset},
            headers=headers,
            timeout=timeout,
        )
        raise_for_status(resp)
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
    location_groups: dict[str, tuple[str, ...]],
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
    group_of = {
        label: group
        for group, labels in location_groups.items()
        for label in normalize_label(pd.Series(labels, dtype=str))
    }
    df["location_group"] = df["location_description"].map(group_of)
    in_period = (df["date"] >= pd.Timestamp(start)) & (
        df["date"] < pd.Timestamp(end) + pd.Timedelta(days=1)
    )
    keep = (
        (df["primary_type"] == primary_type.upper())
        & df["location_group"].notna()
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


def location_share_by_year(raw: pd.DataFrame) -> pd.DataFrame:
    """Share of each location label within each year, most frequent labels first."""
    counts = pd.crosstab(
        normalize_label(raw["location_description"]).rename("location_description"),
        pd.to_datetime(raw["date"], format="ISO8601").dt.year.rename("year"),
    )
    order = counts.sum(axis=1).sort_values(ascending=False).index
    return (counts / counts.sum()).loc[order]


def raw_path(cfg: DataConfig) -> Path:
    p = cfg.period
    return cfg.paths.raw / f"chicago_burglary_{p.history_start:%Y%m%d}_{p.end:%Y%m%d}.parquet"


def raw_csv_path(cfg: DataConfig) -> Path:
    return raw_path(cfg).with_suffix(".csv")


def export_url(cfg: DataConfig) -> str:
    """Single-request URL for the whole raw extract (the period has ~10^5 rows)."""
    params = {
        **soql_params(cfg.crime.primary_type, cfg.period.history_start, cfg.period.end),
        "$limit": EXPORT_LIMIT,
    }
    url = SODA_URL.format(dataset_id=cfg.crime.dataset_id)
    return requests.Request("GET", url, params=params).prepare().url


def clean_path(cfg: DataConfig) -> Path:
    return cfg.paths.interim / "burglary_residential.parquet"


def location_report_path(cfg: DataConfig) -> Path:
    return cfg.paths.interim / "burglary_location_by_year.csv"


def run(cfg: DataConfig, force: bool = False) -> Path:
    raw_file, csv_file = raw_path(cfg), raw_csv_path(cfg)
    if force or not raw_file.exists():
        if csv_file.exists() and not force:
            raw = pd.read_csv(csv_file, dtype=str)
            log.info("imported %d rows from %s", len(raw), csv_file)
            if len(raw) >= EXPORT_LIMIT:
                raise ValueError(f"{csv_file} hit the export limit and is likely truncated")
        else:
            params = soql_params(cfg.crime.primary_type, cfg.period.history_start, cfg.period.end)
            with requests.Session() as session:
                url = SODA_URL.format(dataset_id=cfg.crime.dataset_id)
                raw = fetch_paged(session, url, params)
        raw_file.parent.mkdir(parents=True, exist_ok=True)
        raw.to_parquet(raw_file, index=False)
        log.info("saved %d raw rows to %s", len(raw), raw_file)
    raw = pd.read_parquet(raw_file)

    shares = location_share_by_year(raw)
    location_report_path(cfg).parent.mkdir(parents=True, exist_ok=True)
    shares.to_csv(location_report_path(cfg))
    unseen = set(normalize_label(pd.Series(cfg.crime.all_labels))) - set(shares.index)
    if unseen:
        log.warning("configured residential labels absent from the data: %s", sorted(unseen))

    events = clean_burglary(
        raw,
        cfg.crime.primary_type,
        cfg.crime.location_groups,
        cfg.period.history_start,
        cfg.period.end,
    )
    out = clean_path(cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    events.to_parquet(out, index=False)
    log.info(
        "kept %d of %d rows, by group %s -> %s",
        len(events),
        len(raw),
        events["location_group"].value_counts().to_dict(),
        out,
    )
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
