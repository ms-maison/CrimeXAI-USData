from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from crime_xai.config import DataConfig, load_data_config

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(0)


@pytest.fixture
def data_config() -> DataConfig:
    return load_data_config(REPO_ROOT / "configs" / "data.yaml")


@pytest.fixture
def irregular_lookup() -> np.ndarray:
    """6x7 grid with a few cells outside the study area, like a city edge."""
    mask = np.ones((6, 7), dtype=bool)
    mask[0, :2] = False
    mask[5, 5:] = False
    mask[2, 3] = False
    lookup = np.full(mask.shape, -1, dtype=np.int64)
    lookup[mask] = np.arange(mask.sum())
    return lookup
