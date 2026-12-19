from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

from crime_xai.config import DataConfig, load_data_config
from crime_xai.features.weeks import first_week_from, full_weeks_until, week_origin, week_starts

log = logging.getLogger(__name__)

GSOD_MISSING = 9999.9
WEATHER_COLUMNS = ["temp_c", "rh", "prcp_mm"]


def gsod_files(cfg: DataConfig) -> dict[Path, str]:
    """Local path -> download URL, one GSOD file per year."""
    years = range(cfg.period.history_start.year, cfg.period.end.year + 1)
    w = cfg.weather
    return {cfg.paths.raw / w.gsod_file.format(year=y): w.gsod_url.format(year=y) for y in years}


def ghcnd_path(cfg: DataConfig) -> Path:
    return cfg.paths.raw / cfg.weather.ghcnd_file


def relative_humidity(temp_c: pd.Series, dewpoint_c: pd.Series) -> pd.Series:
    """Magnus formula (Alduchov and Eskridge, 1996), in percent."""

    def vapour(t: pd.Series) -> pd.Series:
        return np.exp(17.625 * t / (243.04 + t))

    return 100 * vapour(dewpoint_c) / vapour(temp_c)


def read_gsod(paths: list[Path]) -> pd.DataFrame:
    raw = pd.concat(
        [pd.read_csv(p, usecols=["DATE", "TEMP", "DEWP"]) for p in paths], ignore_index=True
    )
    raw = raw.replace(GSOD_MISSING, np.nan)
    temp_c = (raw["TEMP"] - 32) / 1.8
    dewpoint_c = (raw["DEWP"] - 32) / 1.8
    return pd.DataFrame(
        {"temp_c": temp_c.to_numpy(), "rh": relative_humidity(temp_c, dewpoint_c).to_numpy()},
        index=pd.DatetimeIndex(pd.to_datetime(raw["DATE"]), name="date"),
    )


def read_ghcnd(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path, usecols=["DATE", "PRCP"], low_memory=False)
    # GHCN-Daily stores precipitation in tenths of a millimetre.
    return pd.DataFrame(
        {"prcp_mm": (raw["PRCP"] / 10).to_numpy()},
        index=pd.DatetimeIndex(pd.to_datetime(raw["DATE"]), name="date"),
    )


def weekly_weather(daily: pd.DataFrame, origin: pd.Timestamp, n_weeks: int) -> pd.DataFrame:
    """Mean temperature and humidity, total precipitation per Monday-Sunday week. Weeks with a
    missing day are NaN."""
    days = pd.date_range(origin, periods=7 * n_weeks, freq="D")
    daily = daily.reindex(days)
    week = np.repeat(np.arange(n_weeks), 7)
    grouped = daily.groupby(week)
    out = grouped[["temp_c", "rh"]].mean().join(grouped[["prcp_mm"]].sum())
    out[grouped.count().lt(7).any(axis=1)] = np.nan
    out.index.name = "week"
    return out[WEATHER_COLUMNS]


def calendar_features(origin: pd.Timestamp, n_weeks: int) -> pd.DataFrame:
    starts = week_starts(origin, n_weeks)
    holidays = USFederalHolidayCalendar().holidays(starts[0], starts[-1] + pd.Timedelta(days=6))
    holiday_weeks = np.unique((holidays - origin).days // 7)
    return pd.DataFrame(
        {
            "week_of_year": starts.isocalendar().week.to_numpy().astype(np.int8),
            "holiday": np.isin(np.arange(n_weeks), holiday_weeks).astype(np.int8),
        },
        index=pd.RangeIndex(n_weeks, name="week"),
    )


def time_features(cfg: DataConfig, daily: pd.DataFrame) -> pd.DataFrame:
    """One row per week index of the panel; weather is taken `lag_weeks` before the week."""
    origin = week_origin(cfg.period.history_start)
    n_weeks = full_weeks_until(origin, cfg.period.end)
    first_week = first_week_from(origin, cfg.period.start)
    lag = cfg.weather.lag_weeks
    if not 0 <= lag <= first_week:
        raise ValueError(f"weather lag_weeks must be in [0, {first_week}], got {lag}")

    weather = weekly_weather(daily, origin, n_weeks).shift(lag).astype(np.float32)
    out = calendar_features(origin, n_weeks).join(weather).iloc[first_week:]
    missing = out.index[out[WEATHER_COLUMNS].isna().any(axis=1)]
    if len(missing):
        starts = week_starts(origin, n_weeks)[missing - lag]
        raise ValueError(
            f"weather has missing days in weeks starting {[str(d) for d in starts.date]}"
        )
    return out.reset_index().astype({"week": np.int16})


def load_daily_weather(cfg: DataConfig) -> pd.DataFrame:
    return read_gsod(list(gsod_files(cfg))).join(read_ghcnd(ghcnd_path(cfg)), how="outer")


def main() -> None:
    parser = argparse.ArgumentParser(description="Check the weekly calendar and weather table.")
    parser.add_argument("--config", default="configs/data.yaml")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    cfg = load_data_config(args.config)
    table = time_features(cfg, load_daily_weather(cfg))
    log.info("%d weeks\n%s", len(table), table.describe().round(2).to_string())


if __name__ == "__main__":
    main()
