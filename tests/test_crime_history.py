from __future__ import annotations

import numpy as np
import pytest

from crime_xai.config import HistoryFeatureSpec
from crime_xai.features.crime_history import (
    history_features,
    ring_sum,
    trailing_sum,
    weekly_counts,
)

SPEC = HistoryFeatureSpec(lag_weeks=(1, 2, 4, 8), rings=(1, 2), ring_weeks=(1, 2, 4))


def test_weekly_counts_drops_events_outside_grid_or_period():
    cells = np.array([0, 0, 1, -1, 2, 1])
    weeks = np.array([0, 0, 3, 1, 5, -1])
    counts = weekly_counts(cells, weeks, n_cells=3, n_weeks=4)
    expected = np.zeros((3, 4), dtype=np.int32)
    expected[0, 0] = 2
    expected[1, 3] = 1
    np.testing.assert_array_equal(counts, expected)


def test_trailing_sum_matches_naive_loop(rng):
    counts = rng.poisson(0.5, size=(5, 30))
    for window in (1, 3, 7):
        out = trailing_sum(counts, window)
        for t in range(counts.shape[1]):
            np.testing.assert_array_equal(out[:, t], counts[:, max(0, t - window) : t].sum(axis=1))


def test_trailing_sum_rejects_empty_window():
    with pytest.raises(ValueError, match="window"):
        trailing_sum(np.zeros((2, 3)), 0)


def test_ring_sum_matches_naive_neighbourhood(irregular_lookup, rng):
    n_cells = int((irregular_lookup >= 0).sum())
    counts = rng.poisson(1.0, size=(n_cells, 4))
    for radius in (1, 2):
        out = ring_sum(counts, irregular_lookup, radius)
        for r, c in zip(*np.nonzero(irregular_lookup >= 0), strict=True):
            expected = np.zeros(counts.shape[1], dtype=np.int64)
            for rr in range(r - radius, r + radius + 1):
                for cc in range(c - radius, c + radius + 1):
                    on_ring = max(abs(rr - r), abs(cc - c)) == radius
                    in_bounds = (
                        0 <= rr < irregular_lookup.shape[0] and 0 <= cc < irregular_lookup.shape[1]
                    )
                    if on_ring and in_bounds and irregular_lookup[rr, cc] >= 0:
                        expected += counts[irregular_lookup[rr, cc]]
            np.testing.assert_array_equal(out[irregular_lookup[r, c]], expected)


def test_ring_sum_excludes_own_cell(irregular_lookup):
    n_cells = int((irregular_lookup >= 0).sum())
    counts = np.zeros((n_cells, 1), dtype=np.int32)
    centre = irregular_lookup[3, 3]
    counts[centre] = 5
    out = ring_sum(counts, irregular_lookup, 1)
    assert out[centre, 0] == 0
    assert out[irregular_lookup[4, 4], 0] == 5


@pytest.mark.parametrize("t", [1, 7, 15, 29])
def test_history_features_do_not_use_current_or_future_weeks(irregular_lookup, rng, t):
    n_cells = int((irregular_lookup >= 0).sum())
    counts = rng.poisson(0.3, size=(n_cells, 30)).astype(np.int32)
    perturbed = counts.copy()
    perturbed[:, t:] = rng.poisson(5.0, size=perturbed[:, t:].shape)

    before = history_features(counts, irregular_lookup, SPEC)
    after = history_features(perturbed, irregular_lookup, SPEC)
    for name in before:
        np.testing.assert_array_equal(
            before[name][:, : t + 1], after[name][:, : t + 1], err_msg=name
        )


def test_history_features_react_to_previous_week(irregular_lookup):
    n_cells = int((irregular_lookup >= 0).sum())
    counts = np.zeros((n_cells, 10), dtype=np.int32)
    centre = irregular_lookup[3, 3]
    counts[centre, 4] = 1

    feats = history_features(counts, irregular_lookup, SPEC)
    assert feats["lag_1w"][centre, 4] == 0
    assert feats["lag_1w"][centre, 5] == 1
    assert feats["lag_4w"][centre, 8] == 1
    assert feats["lag_4w"][centre, 9] == 0
    assert feats["ring1_1w"][irregular_lookup[2, 2], 5] == 1
    assert feats["ring2_1w"][irregular_lookup[1, 1], 5] == 1
