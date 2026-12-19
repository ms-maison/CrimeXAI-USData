from __future__ import annotations

import pytest

from crime_xai.config import CrimeSource


def _source(**overrides) -> CrimeSource:
    kwargs = {
        "dataset_id": "x",
        "primary_type": "BURGLARY",
        "location_groups": {"dwelling": ("RESIDENCE",), "garage": ("RESIDENCE-GARAGE",)},
        "target_groups": ("dwelling",),
    }
    return CrimeSource(**{**kwargs, **overrides})


def test_target_name_joins_groups():
    assert _source(target_groups=("dwelling", "garage")).target_name == "dwelling+garage"


@pytest.mark.parametrize("target_groups", [(), ("dwelling", "shed")])
def test_rejects_empty_or_unknown_target_groups(target_groups):
    with pytest.raises(ValueError, match="target_groups"):
        _source(target_groups=target_groups)


def test_rejects_label_in_two_groups():
    with pytest.raises(ValueError, match="more than one group"):
        _source(location_groups={"a": ("RESIDENCE",), "b": ("RESIDENCE",)})


def test_project_config_targets_dwelling_only(data_config):
    assert data_config.crime.target_groups == ("dwelling",)
    assert "RESIDENCE-GARAGE" in data_config.crime.location_groups["garage"]
