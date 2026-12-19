from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class Period:
    history_start: date
    start: date
    end: date


@dataclass(frozen=True)
class CrimeSource:
    dataset_id: str
    primary_type: str
    residential_locations: tuple[str, ...]


@dataclass(frozen=True)
class HistoryFeatureSpec:
    lag_weeks: tuple[int, ...]
    rings: tuple[int, ...]
    ring_weeks: tuple[int, ...]

    @property
    def max_lookback(self) -> int:
        return max((*self.lag_weeks, *self.ring_weeks))


@dataclass(frozen=True)
class Paths:
    raw: Path
    interim: Path
    processed: Path


@dataclass(frozen=True)
class DataConfig:
    crs: str
    cell_size_m: float
    period: Period
    splits: dict[str, tuple[int, int]]
    crime: CrimeSource
    boundary_url: str
    history: HistoryFeatureSpec
    paths: Paths


def _as_date(value: Any) -> date:
    return value if isinstance(value, date) else date.fromisoformat(str(value))


def load_data_config(path: str | Path) -> DataConfig:
    cfg = yaml.safe_load(Path(path).read_text())
    period = Period(**{k: _as_date(v) for k, v in cfg["period"].items()})
    if not period.history_start <= period.start <= period.end:
        raise ValueError(f"period dates out of order: {period}")
    return DataConfig(
        crs=cfg["crs"],
        cell_size_m=float(cfg["grid"]["cell_size_m"]),
        period=period,
        splits={name: (int(lo), int(hi)) for name, (lo, hi) in cfg["splits"].items()},
        crime=CrimeSource(
            dataset_id=cfg["crime"]["dataset_id"],
            primary_type=cfg["crime"]["primary_type"],
            residential_locations=tuple(cfg["crime"]["residential_locations"]),
        ),
        boundary_url=cfg["boundary"]["url"],
        history=HistoryFeatureSpec(**{k: tuple(v) for k, v in cfg["history_features"].items()}),
        paths=Paths(**{k: Path(v) for k, v in cfg["paths"].items()}),
    )
