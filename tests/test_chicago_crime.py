from __future__ import annotations

from dataclasses import replace
from datetime import date
from urllib.parse import parse_qs, urlparse

import pandas as pd
import pytest
import requests

from crime_xai.config import Paths
from crime_xai.ingest.chicago_crime import (
    EXPORT_LIMIT,
    SODA_URL,
    clean_burglary,
    export_url,
    fetch_paged,
    location_share_by_year,
    raw_csv_path,
    raw_path,
    run,
    soql_params,
)
from crime_xai.ingest.socrata import auth_headers

GROUPS = {"dwelling": ("RESIDENCE", "APARTMENT"), "garage": ("RESIDENCE - GARAGE",)}


def _raw(**overrides) -> dict:
    row = {
        "id": "1",
        "case_number": "HX1",
        "date": "2015-03-01T10:00:00.000",
        "primary_type": "BURGLARY",
        "description": "FORCIBLE ENTRY",
        "location_description": "RESIDENCE",
        "latitude": "41.88",
        "longitude": "-87.63",
    }
    return {**row, **overrides}


def _clean(rows: list[dict]) -> pd.DataFrame:
    return clean_burglary(
        pd.DataFrame(rows), "BURGLARY", GROUPS, date(2015, 1, 1), date(2019, 12, 31)
    )


def test_clean_keeps_residential_burglary():
    out = _clean([_raw()])
    assert len(out) == 1
    assert out.loc[0, "date"] == pd.Timestamp("2015-03-01 10:00")
    assert out.loc[0, "latitude"] == pytest.approx(41.88)


@pytest.mark.parametrize(
    "override",
    [
        {"primary_type": "THEFT"},
        {"location_description": "STREET"},
        {"location_description": None},
        {"latitude": None},
        {"longitude": ""},
        {"date": "2014-12-31T23:59:59.000"},
        {"date": "2020-01-01T00:00:00.000"},
    ],
)
def test_clean_drops_rows_outside_scope(override):
    assert _clean([_raw(**override)]).empty


def test_clean_normalizes_location_labels():
    out = _clean([_raw(location_description="  residence -   garage ")])
    assert out.loc[0, "location_description"] == "RESIDENCE - GARAGE"
    assert out.loc[0, "location_group"] == "garage"


def test_clean_tags_each_row_with_its_location_group():
    out = _clean([_raw(id="1"), _raw(id="2", location_description="RESIDENCE - GARAGE")])
    assert out.set_index("id")["location_group"].to_dict() == {"1": "dwelling", "2": "garage"}


def test_clean_keeps_last_day_of_period_and_dedups_ids():
    out = _clean([_raw(date="2019-12-31T23:59:00.000"), _raw(date="2019-12-31T23:59:00.000")])
    assert len(out) == 1


def test_soql_params_use_exclusive_end():
    where = soql_params("BURGLARY", date(2014, 1, 1), date(2019, 12, 31))["$where"]
    assert "date >= '2014-01-01T00:00:00'" in where
    assert "date < '2020-01-01T00:00:00'" in where


class _FakeResponse:
    def __init__(self, text: str, status_code: int = 200):
        self.text = text
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))


class _FakeSession:
    def __init__(self, n_rows: int, status_code: int = 200):
        self.n_rows = n_rows
        self.status_code = status_code
        self.offsets: list[int] = []
        self.headers: list[dict] = []

    def get(self, url, params, headers, timeout):
        offset, limit = params["$offset"], params["$limit"]
        self.offsets.append(offset)
        self.headers.append(headers)
        if self.status_code != 200:
            return _FakeResponse("", self.status_code)
        ids = range(offset, min(offset + limit, self.n_rows))
        return _FakeResponse("id\n" + "".join(f"{i}\n" for i in ids))


@pytest.mark.parametrize(("n_rows", "expected_offsets"), [(5, [0, 2, 4]), (4, [0, 2, 4]), (0, [0])])
def test_fetch_paged_reads_until_short_page(n_rows, expected_offsets, monkeypatch):
    monkeypatch.delenv("SOCRATA_APP_TOKEN", raising=False)
    session = _FakeSession(n_rows)
    out = fetch_paged(session, "http://fake", {}, page_size=2)
    assert session.offsets == expected_offsets
    assert out["id"].tolist() == [str(i) for i in range(n_rows)]


def test_fetch_paged_sends_app_token(monkeypatch):
    monkeypatch.setenv("SOCRATA_APP_TOKEN", "abc")
    session = _FakeSession(1)
    fetch_paged(session, "http://fake", {}, page_size=2)
    assert session.headers == [{"X-App-Token": "abc"}]


def test_fetch_paged_explains_403(monkeypatch):
    monkeypatch.setenv("SOCRATA_APP_TOKEN", "abc")
    with pytest.raises(PermissionError, match="curl_commands"):
        fetch_paged(_FakeSession(1, status_code=403), "http://fake", {}, page_size=2)


def test_export_url_requests_whole_period_in_one_call(data_config):
    query = parse_qs(urlparse(export_url(data_config)).query)
    assert query["$limit"] == [str(EXPORT_LIMIT)]
    assert "date >= '2014-01-01T00:00:00'" in query["$where"][0]
    assert query["$select"][0].split(",")[0] == "id"


def test_run_imports_csv_copied_into_raw_without_downloading(data_config, tmp_path, monkeypatch):
    cfg = replace(data_config, paths=Paths(tmp_path / "raw", tmp_path / "interim", tmp_path / "p"))
    cfg.paths.raw.mkdir()
    pd.DataFrame([_raw(), _raw(id="2", location_description="STREET")]).to_csv(
        raw_csv_path(cfg), index=False
    )

    def no_network(*args, **kwargs):
        raise AssertionError("must not download when a raw CSV is present")

    monkeypatch.setattr("crime_xai.ingest.chicago_crime.fetch_paged", no_network)
    out = run(cfg)
    assert raw_path(cfg).exists()
    assert pd.read_parquet(out)["id"].tolist() == ["1"]


@pytest.mark.network
def test_soda_endpoint_returns_expected_columns(data_config):
    params = soql_params("BURGLARY", date(2015, 1, 1), date(2015, 1, 1))
    with requests.Session() as session:
        resp = session.get(
            SODA_URL.format(dataset_id=data_config.crime.dataset_id),
            params={**params, "$limit": 5},
            headers=auth_headers(),
            timeout=60,
        )
    resp.raise_for_status()
    assert set(resp.text.splitlines()[0].replace('"', "").split(",")) >= {"id", "date"}


def test_location_share_by_year_exposes_label_changes():
    raw = pd.DataFrame(
        [
            _raw(date="2019-05-01T00:00:00.000", location_description="RESIDENCE-GARAGE"),
            _raw(date="2019-06-01T00:00:00.000", location_description="APARTMENT"),
            _raw(date="2021-05-01T00:00:00.000", location_description="RESIDENCE - GARAGE"),
            _raw(date="2021-06-01T00:00:00.000", location_description="apartment"),
        ]
    )
    shares = location_share_by_year(raw)
    assert list(shares.columns) == [2019, 2021]
    assert shares.loc["APARTMENT"].tolist() == [0.5, 0.5]
    assert shares.loc["RESIDENCE-GARAGE"].tolist() == [0.5, 0.0]
    assert shares.loc["RESIDENCE - GARAGE"].tolist() == [0.0, 0.5]
