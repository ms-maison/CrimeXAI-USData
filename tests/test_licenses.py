from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

from crime_xai.config import LicenseSpec
from crime_xai.features.licenses import in_force, license_points, matches

SPEC = LicenseSpec(
    url="http://fake/licenses.csv",
    file=Path("licenses.csv"),
    snapshot=date(2018, 1, 1),
    classes={
        "bar": {"license_description": ("Tavern",)},
        "shop": {
            "license_description": ("Limited Business License",),
            "business_activity": ("Retail Sale",),
        },
    },
    radius_m=400,
    margin_m=2000,
)


def licenses(**overrides) -> pd.DataFrame:
    row = {
        "id": "1",
        "account_number": "10",
        "site_number": "1",
        "license_description": "Tavern",
        "business_activity": None,
        "license_start_date": "2017-06-16",
        "expiration_date": "2019-06-15",
        "license_status": "AAI",
        "license_status_change_date": None,
        "latitude": "41.9",
        "longitude": "-87.7",
    }
    n = max((len(v) for v in overrides.values() if isinstance(v, list)), default=1)
    data = {k: overrides.get(k, row[k]) for k in row}
    data = {k: v if isinstance(v, list) else [v] * n for k, v in data.items()}
    return pd.DataFrame(data)


def test_in_force_needs_snapshot_between_start_and_expiry():
    frame = licenses(
        license_start_date=["2017-06-16", "2018-01-02", "2016-01-01"],
        expiration_date=["2019-06-15", "2020-01-01", "2018-01-01"],
    )
    assert in_force(frame, pd.Timestamp("2018-01-01")).tolist() == [True, False, False]


def test_cancelled_or_revoked_license_ends_at_its_status_change():
    frame = licenses(
        license_status=["AAC", "REV", "AAC"],
        license_status_change_date=["2017-09-01", "2017-12-31", "2018-03-01"],
    )
    assert in_force(frame, pd.Timestamp("2018-01-01")).tolist() == [False, False, True]


def test_shop_needs_a_retail_activity_among_several():
    frame = licenses(
        license_description="Limited Business License",
        business_activity=[
            "Hair Services | Retail Sales of General Merchandise",
            "Operation of an Administrative Commercial Office",
            None,
        ],
    )
    assert matches(frame, SPEC.classes["shop"]).tolist() == [True, False, False]


def test_points_keep_one_per_site_and_drop_missing_coordinates():
    frame = licenses(
        id=["1", "2", "2", "3", "4"],
        account_number=["10", "10", "10", "11", "12"],
        site_number=["1", "1", "1", "1", "1"],
        latitude=["41.9", "41.9", "41.9", "41.8", None],
    )

    points = license_points(frame, SPEC)

    assert points["class"].tolist() == ["bar", "bar"]
    assert points["lat"].tolist() == [41.9, 41.8]
