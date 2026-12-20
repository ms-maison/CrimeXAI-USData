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
    location_groups: dict[str, tuple[str, ...]]
    target_groups: tuple[str, ...]

    def __post_init__(self) -> None:
        labels = self.all_labels
        if len(labels) != len(set(labels)):
            raise ValueError("a location label is listed in more than one group")
        unknown = set(self.target_groups) - set(self.location_groups)
        if not self.target_groups or unknown:
            raise ValueError(f"target_groups must be non-empty groups, unknown: {sorted(unknown)}")

    @property
    def all_labels(self) -> list[str]:
        return [label for labels in self.location_groups.values() for label in labels]

    @property
    def target_name(self) -> str:
        return "+".join(self.target_groups)


@dataclass(frozen=True)
class LanduseSpec:
    url: str
    file: Path
    code_field: str
    classes: dict[str, tuple[str, ...]]
    residential_classes: tuple[str, ...]
    min_residential_share: float

    def __post_init__(self) -> None:
        codes = [code for codes in self.classes.values() for code in codes]
        if len(codes) != len(set(codes)):
            raise ValueError("a land-use code is listed in more than one class")
        unknown = set(self.residential_classes) - set(self.classes)
        if not self.residential_classes or unknown:
            raise ValueError(
                f"residential_classes must be non-empty classes, unknown: {sorted(unknown)}"
            )

    @property
    def class_of(self) -> dict[str, str]:
        return {code: name for name, codes in self.classes.items() for code in codes}


@dataclass(frozen=True)
class WeatherSpec:
    gsod_url: str
    gsod_file: str
    ghcnd_url: str
    ghcnd_file: Path
    lag_weeks: int


ACS_REQUIRED = (
    "population",
    "median_income",
    "labor_force",
    "unemployed",
    "occupied_units",
    "renter_units",
    "housing_units",
    "vacant_units",
)


@dataclass(frozen=True)
class AcsSpec:
    year: int
    state: str
    counties: tuple[str, ...]
    variables: dict[str, str]
    race_groups: tuple[str, ...]
    block_groups_url: str

    def __post_init__(self) -> None:
        unknown = (set(ACS_REQUIRED) | set(self.race_groups)) - set(self.variables)
        if unknown:
            raise ValueError(f"acs.variables is missing {sorted(unknown)}")

    def api_url(self, county: str, key: str | None = None) -> str:
        url = (
            f"https://api.census.gov/data/{self.year}/acs/acs5"
            f"?get=GEO_ID,{','.join(self.variables.values())}"
            f"&for=block%20group:*&in=state:{self.state}&in=county:{county}&in=tract:*"
        )
        return f"{url}&key={key}" if key else url

    def file(self, county: str) -> Path:
        return Path(f"acs{self.year}_5y/bg_{self.state}{county}.json")


@dataclass(frozen=True)
class KaggleSpec:
    dataset: str
    title: str
    license: str


@dataclass(frozen=True)
class SmartLocationSpec:
    url: str
    gdb: str
    variables: dict[str, str]


@dataclass(frozen=True)
class LicenseSpec:
    url: str
    file: Path
    snapshot: date
    # class -> {"license_description": names, optional "business_activity": prefixes}
    classes: dict[str, dict[str, tuple[str, ...]]]
    radius_m: float
    margin_m: float


@dataclass(frozen=True)
class PoiSpec:
    url: str
    classes: dict[str, dict[str, tuple[str, ...]]]
    radius_m: float
    margin_m: float
    # Classes mapped as lines (e.g. motorways): points every line_step_m along each way, and
    # only a distance feature.
    lines: tuple[str, ...] = ()
    line_step_m: float = 50.0

    @property
    def keys(self) -> tuple[str, ...]:
        return tuple(sorted({key for tags in self.classes.values() for key in tags}))

    def match(self, tags: dict[str, str]) -> list[str]:
        return [
            name
            for name, wanted in self.classes.items()
            if any(
                key in tags and ("*" in values or tags[key] in values)
                for key, values in wanted.items()
            )
        ]


@dataclass(frozen=True)
class HistoryFeatureSpec:
    lag_weeks: tuple[int, ...]
    # ring distance -> windows summed over the cells at that distance
    ring_weeks: dict[int, tuple[int, ...]]
    history_mean: bool = False

    @property
    def max_lookback(self) -> int:
        return max((*self.lag_weeks, *(k for weeks in self.ring_weeks.values() for k in weeks)))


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
    boundary_geoid: str
    landuse: LanduseSpec
    weather: WeatherSpec
    acs: AcsSpec
    poi: PoiSpec
    licenses: LicenseSpec
    smart_location: SmartLocationSpec
    kaggle: KaggleSpec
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
            location_groups={
                group: tuple(labels) for group, labels in cfg["crime"]["location_groups"].items()
            },
            target_groups=tuple(cfg["crime"]["target_groups"]),
        ),
        boundary_url=cfg["boundary"]["url"],
        boundary_geoid=str(cfg["boundary"]["geoid"]),
        landuse=LanduseSpec(
            url=cfg["landuse"]["url"],
            file=Path(cfg["landuse"]["file"]),
            code_field=cfg["landuse"]["code_field"],
            classes={
                name: tuple(str(c) for c in codes)
                for name, codes in cfg["landuse"]["classes"].items()
            },
            residential_classes=tuple(cfg["landuse"]["residential_classes"]),
            min_residential_share=float(cfg["landuse"]["min_residential_share"]),
        ),
        weather=WeatherSpec(**{**cfg["weather"], "ghcnd_file": Path(cfg["weather"]["ghcnd_file"])}),
        acs=AcsSpec(
            year=int(cfg["acs"]["year"]),
            state=str(cfg["acs"]["state"]),
            counties=tuple(str(c) for c in cfg["acs"]["counties"]),
            variables={name: str(code) for name, code in cfg["acs"]["variables"].items()},
            race_groups=tuple(cfg["acs"]["race_groups"]),
            block_groups_url=cfg["acs"]["block_groups_url"],
        ),
        poi=PoiSpec(
            url=cfg["poi"]["url"],
            classes={
                name: {key: tuple(str(v) for v in values) for key, values in tags.items()}
                for name, tags in cfg["poi"]["classes"].items()
            },
            radius_m=float(cfg["poi"]["radius_m"]),
            margin_m=float(cfg["poi"]["margin_m"]),
            lines=tuple(cfg["poi"].get("lines", ())),
            line_step_m=float(cfg["poi"].get("line_step_m", 50.0)),
        ),
        licenses=LicenseSpec(
            url=cfg["business_licenses"]["url"],
            file=Path(cfg["business_licenses"]["file"]),
            snapshot=_as_date(cfg["business_licenses"]["snapshot"]),
            classes={
                name: {key: tuple(str(v) for v in values) for key, values in rule.items()}
                for name, rule in cfg["business_licenses"]["classes"].items()
            },
            radius_m=float(cfg["business_licenses"]["radius_m"]),
            margin_m=float(cfg["business_licenses"]["margin_m"]),
        ),
        smart_location=SmartLocationSpec(
            url=cfg["smart_location"]["url"],
            gdb=cfg["smart_location"]["gdb"],
            variables={k: str(v) for k, v in cfg["smart_location"]["variables"].items()},
        ),
        kaggle=KaggleSpec(**{k: str(v) for k, v in cfg["kaggle"].items()}),
        history=HistoryFeatureSpec(
            lag_weeks=tuple(cfg["history_features"]["lag_weeks"]),
            ring_weeks={
                int(d): tuple(weeks) for d, weeks in cfg["history_features"]["ring_weeks"].items()
            },
            history_mean=bool(cfg["history_features"].get("history_mean", False)),
        ),
        paths=Paths(**{k: Path(v) for k, v in cfg["paths"].items()}),
    )
