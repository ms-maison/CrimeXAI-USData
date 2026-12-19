from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd


def week_origin(day: date) -> pd.Timestamp:
    """Monday on or before `day`; week 0 starts here."""
    ts = pd.Timestamp(day)
    return ts - pd.Timedelta(days=ts.day_of_week)


def week_index(timestamps: pd.Series, origin: pd.Timestamp) -> np.ndarray:
    days = (pd.to_datetime(timestamps).dt.normalize() - origin).dt.days.to_numpy()
    return days // 7


def full_weeks_until(origin: pd.Timestamp, end: date) -> int:
    """Number of complete Monday-Sunday weeks between `origin` and `end` (inclusive)."""
    return ((pd.Timestamp(end) - origin).days + 1) // 7


def first_week_from(origin: pd.Timestamp, start: date) -> int:
    """Index of the first week that starts on or after `start`."""
    return -(-(pd.Timestamp(start) - origin).days // 7)


def week_starts(origin: pd.Timestamp, n_weeks: int) -> pd.DatetimeIndex:
    return pd.date_range(origin, periods=n_weeks, freq="7D")


def assign_split(years: np.ndarray, splits: dict[str, tuple[int, int]]) -> np.ndarray:
    out = np.full(len(years), "", dtype=object)
    for name, (lo, hi) in splits.items():
        mask = (years >= lo) & (years <= hi)
        if (out[mask] != "").any():
            raise ValueError(f"split '{name}' overlaps another split")
        out[mask] = name
    return out
