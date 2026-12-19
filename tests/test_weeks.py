from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from crime_xai.features.weeks import (
    assign_split,
    first_week_from,
    full_weeks_until,
    week_index,
    week_origin,
)


def test_week_origin_is_monday_on_or_before():
    assert week_origin(date(2014, 1, 1)) == pd.Timestamp("2013-12-30")
    assert week_origin(date(2013, 12, 30)) == pd.Timestamp("2013-12-30")


def test_week_index_uses_calendar_day_not_time_of_day():
    origin = pd.Timestamp("2013-12-30")
    ts = pd.Series(pd.to_datetime(["2013-12-30 00:00", "2014-01-05 23:59", "2014-01-06 00:00"]))
    np.testing.assert_array_equal(week_index(ts, origin), [0, 0, 1])


def test_week_bounds_keep_only_full_weeks():
    origin = pd.Timestamp("2013-12-30")
    assert full_weeks_until(origin, date(2014, 1, 5)) == 1
    assert full_weeks_until(origin, date(2014, 1, 4)) == 0
    assert first_week_from(origin, date(2013, 12, 30)) == 0
    assert first_week_from(origin, date(2013, 12, 31)) == 1


def test_assign_split_follows_config_years(data_config):
    years = np.arange(2014, 2021)
    out = assign_split(years, data_config.splits)
    assert list(out) == ["", "train", "train", "train", "val", "test", ""]


def test_assign_split_rejects_overlap():
    with pytest.raises(ValueError, match="overlaps"):
        assign_split(np.array([2017, 2018]), {"train": (2015, 2018), "val": (2018, 2018)})


def test_config_leaves_enough_history(data_config):
    origin = week_origin(data_config.period.history_start)
    first = first_week_from(origin, data_config.period.start)
    assert first >= data_config.history.max_lookback
