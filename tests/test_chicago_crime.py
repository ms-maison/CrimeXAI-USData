from __future__ import annotations

from datetime import date

import pandas as pd
import pytest
import requests

from crime_xai.ingest.chicago_crime import (
    SODA_URL,
    clean_burglary,
    fetch_paged,
    soql_params,
)

RESIDENTIAL = ("RESIDENCE", "APARTMENT", "RESIDENCE - GARAGE")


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
        pd.DataFrame(rows), "BURGLARY", RESIDENTIAL, date(2015, 1, 1), date(2019, 12, 31)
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


def test_clean_keeps_last_day_of_period_and_dedups_ids():
    out = _clean([_raw(date="2019-12-31T23:59:00.000"), _raw(date="2019-12-31T23:59:00.000")])
    assert len(out) == 1


def test_soql_params_use_exclusive_end():
    where = soql_params("BURGLARY", date(2014, 1, 1), date(2019, 12, 31))["$where"]
    assert "date >= '2014-01-01T00:00:00'" in where
    assert "date < '2020-01-01T00:00:00'" in where


class _FakeResponse:
    def __init__(self, text: str):
        self.text = text

    def raise_for_status(self) -> None:
        pass


class _FakeSession:
    def __init__(self, n_rows: int):
        self.n_rows = n_rows
        self.offsets: list[int] = []

    def get(self, url, params, headers, timeout):
        offset, limit = params["$offset"], params["$limit"]
        self.offsets.append(offset)
        ids = range(offset, min(offset + limit, self.n_rows))
        return _FakeResponse("id\n" + "".join(f"{i}\n" for i in ids))


@pytest.mark.parametrize(("n_rows", "expected_offsets"), [(5, [0, 2, 4]), (4, [0, 2, 4]), (0, [0])])
def test_fetch_paged_reads_until_short_page(n_rows, expected_offsets):
    session = _FakeSession(n_rows)
    out = fetch_paged(session, "http://fake", {}, page_size=2)
    assert session.offsets == expected_offsets
    assert out["id"].tolist() == [str(i) for i in range(n_rows)]


@pytest.mark.network
def test_soda_endpoint_returns_expected_columns(data_config):
    params = soql_params("BURGLARY", date(2015, 1, 1), date(2015, 1, 1))
    with requests.Session() as session:
        resp = session.get(
            SODA_URL.format(dataset_id=data_config.crime.dataset_id),
            params={**params, "$limit": 5},
            timeout=60,
        )
    resp.raise_for_status()
    assert set(resp.text.splitlines()[0].replace('"', "").split(",")) >= {"id", "date"}
