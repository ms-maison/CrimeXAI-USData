from __future__ import annotations

from dataclasses import replace
from datetime import date

import numpy as np
import pandas as pd
import pytest

from crime_xai.config import Period
from crime_xai.features.temporal import (
    calendar_features,
    read_ghcnd,
    read_gsod,
    relative_humidity,
    time_features,
    weekly_weather,
)
from crime_xai.ingest.curl_commands import curl_commands

MONDAY = pd.Timestamp("2018-12-31")


def _daily(start: pd.Timestamp, n_days: int) -> pd.DataFrame:
    days = pd.date_range(start, periods=n_days, freq="D")
    i = np.arange(n_days, dtype=float)
    return pd.DataFrame(
        {
            "temp_c": i,
            "rh": 50.0,
            "dew_point_c": i - 5,
            "pressure_hpa": 1015.0,
            "wind_ms": 4.0,
            "prcp_mm": 1.0,
        },
        index=days,
    )


def test_relative_humidity_is_100_at_dew_point_and_lower_when_drier():
    rh = relative_humidity(pd.Series([20.0, 20.0]), pd.Series([20.0, 10.0]))
    assert rh.iloc[0] == pytest.approx(100)
    assert rh.iloc[1] == pytest.approx(52.5, abs=0.5)


def test_weekly_weather_means_sums_and_blanks_incomplete_weeks():
    daily = _daily(MONDAY, 14).drop(MONDAY + pd.Timedelta(days=9))
    out = weekly_weather(daily, MONDAY, 2)
    assert out.loc[0, "temp_c"] == pytest.approx(3.0)
    assert out.loc[0, "prcp_mm"] == pytest.approx(7.0)
    assert out.loc[0, "dew_point_c"] == pytest.approx(-2.0)
    assert out.loc[0, "pressure_hpa"] == pytest.approx(1015.0)
    assert out.loc[1].isna().all()


def test_calendar_features_flag_weeks_with_a_federal_holiday():
    out = calendar_features(MONDAY, 27)
    assert out.loc[0, "week_of_year"] == 1
    assert out.loc[0, "holiday"] == 1  # New Year's Day
    assert out.loc[1, "holiday"] == 0
    assert out.loc[26, "holiday"] == 1  # 4 July 2019 is a Thursday


@pytest.fixture
def small_config(data_config):
    return replace(
        data_config, period=Period(date(2019, 1, 1), date(2019, 1, 14), date(2019, 2, 3))
    )


def test_time_features_cover_panel_weeks_and_lag_weather(small_config):
    daily = _daily(MONDAY, 35)
    now = time_features(small_config, daily).set_index("week")
    lagged = time_features(
        replace(small_config, weather=replace(small_config.weather, lag_weeks=1)), daily
    ).set_index("week")

    assert now.index.tolist() == [2, 3, 4]
    assert now.loc[2, "temp_c"] == pytest.approx(17.0)
    assert lagged.loc[2, "temp_c"] == pytest.approx(10.0)
    assert lagged["holiday"].equals(now["holiday"])


def test_time_features_report_weeks_with_missing_days(small_config):
    daily = _daily(MONDAY, 35).drop(pd.Timestamp("2019-01-23"))
    with pytest.raises(ValueError, match="2019-01-21"):
        time_features(small_config, daily)


def test_read_gsod_converts_units_and_blanks_sentinels(tmp_path):
    path = tmp_path / "gsod.csv"
    pd.DataFrame(
        {
            "DATE": ["2019-01-01", "2019-01-02"],
            "TEMP": [50.0, 9999.9],
            "DEWP": [50.0, 9999.9],
            "SLP": [1013.2, 9999.9],
            "WDSP": [10.0, 999.9],
        }
    ).to_csv(path, index=False)
    out = read_gsod([path])
    assert out.loc["2019-01-01", "temp_c"] == pytest.approx(10.0)
    assert out.loc["2019-01-01", "rh"] == pytest.approx(100.0)
    assert out.loc["2019-01-01", "dew_point_c"] == pytest.approx(10.0)
    assert out.loc["2019-01-01", "pressure_hpa"] == pytest.approx(1013.2)
    assert out.loc["2019-01-01", "wind_ms"] == pytest.approx(5.14444)
    assert out.loc["2019-01-02"].isna().all()


def test_read_ghcnd_converts_tenths_of_mm(tmp_path):
    path = tmp_path / "ghcnd.csv"
    pd.DataFrame({"DATE": ["2019-01-01"], "PRCP": [254], "TMAX": [10]}).to_csv(path, index=False)
    assert read_ghcnd(path).loc["2019-01-01", "prcp_mm"] == pytest.approx(25.4)


def _outputs(lines):
    return [line.split(" -o ")[1].split(" ")[0] for line in lines]


def test_curl_commands_list_each_raw_file_once(data_config):
    lines = curl_commands(data_config, census_key="abc")
    outputs = _outputs(lines)
    assert len(outputs) == len(set(outputs))
    assert sum(o.startswith("noaa_gsod/") for o in outputs) == 6
    acs = [line for line in lines if " -o acs2019_5y/" in line]
    assert len(acs) == len(data_config.acs.counties)
    assert all(line.endswith("&key=abc'") for line in acs)


def test_curl_commands_leave_out_acs_without_key(data_config):
    assert not any(o.startswith("acs") for o in _outputs(curl_commands(data_config)))


def test_curl_commands_skip_files_already_downloaded(data_config, tmp_path):
    cfg = replace(data_config, paths=replace(data_config.paths, raw=tmp_path))
    (tmp_path / "noaa_ghcnd").mkdir()
    (tmp_path / "noaa_ghcnd" / "USW00094846.csv").touch()
    (tmp_path / "cb_2019_17_place_500k").mkdir()

    outputs = _outputs(curl_commands(cfg, missing=True))

    assert "noaa_ghcnd/USW00094846.csv" not in outputs
    assert "cb_2019_17_place_500k.zip" not in outputs
    assert "noaa_gsod/72530094846_2014.csv" in outputs
