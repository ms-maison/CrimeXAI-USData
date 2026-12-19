from __future__ import annotations

import numpy as np
import pytest

from crime_xai.eval.metrics import (
    evaluate,
    expected_calibration_error,
    hit_rates,
    mean_weekly_roc_auc,
)


def test_mean_weekly_roc_auc_skips_single_class_weeks():
    y = np.array([1, 0, 0, 0, 1, 0, 0, 0, 0])
    score = np.array([0.9, 0.1, 0.2, 0.3, 0.2, 0.1, 0.5, 0.4, 0.6])
    week = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])
    # week 0: perfect (1.0); week 1: positive 0.2 beats 0.1, loses to 0.3 (0.5); week 2 skipped
    assert mean_weekly_roc_auc(y, score, week) == pytest.approx(0.75)


def test_hit_rates_count_events_in_top_cells_per_week():
    score = np.array([0.9, 0.8, 0.1, 0.0, 0.1, 0.9, 0.5, 0.3])
    n_events = np.array([2, 0, 1, 1, 0, 0, 3, 1])
    week = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    out = hit_rates(score, n_events, week, area_fractions=(0.25, 0.5))
    # 0.25 of 4 cells -> top 1: week 0 captures 2/4, week 1 captures 0/4
    assert out[0.25] == pytest.approx((2 / 4 + 0 / 4) / 2)
    # 0.5 -> top 2: week 0 captures 2/4, week 1 captures 3/4
    assert out[0.5] == pytest.approx((2 / 4 + 3 / 4) / 2)


def test_hit_rates_ignore_weeks_without_events():
    score = np.array([0.9, 0.1, 0.9, 0.1])
    n_events = np.array([1, 0, 0, 0])
    week = np.array([0, 0, 1, 1])
    assert hit_rates(score, n_events, week, area_fractions=(0.5,))[0.5] == 1.0


def test_hit_rates_are_nan_without_any_event():
    out = hit_rates(np.array([0.5, 0.2]), np.array([0, 0]), np.array([0, 0]), (0.5,))
    assert np.isnan(out[0.5])


def test_ece_is_zero_when_calibrated_per_bin():
    prob = np.array([0.25] * 4 + [0.75] * 4)
    y = np.array([1, 0, 0, 0, 1, 1, 1, 0])
    assert expected_calibration_error(y, prob, n_bins=2, strategy="uniform") == pytest.approx(0)


def test_ece_matches_hand_computation():
    prob = np.array([0.1, 0.1, 0.9, 0.9])
    y = np.array([1, 1, 0, 1])
    # bin [0, 0.5): |1.0 - 0.1| * 0.5; bin [0.5, 1]: |0.5 - 0.9| * 0.5
    expected = 0.5 * 0.9 + 0.5 * 0.4
    assert expected_calibration_error(y, prob, n_bins=2, strategy="uniform") == pytest.approx(
        expected
    )
    assert expected_calibration_error(y, prob, n_bins=2, strategy="quantile") == pytest.approx(
        expected
    )


def test_ece_rejects_unknown_strategy():
    with pytest.raises(ValueError, match="strategy"):
        expected_calibration_error(np.array([0, 1]), np.array([0.2, 0.8]), strategy="kde")


def test_evaluate_reports_pai_as_hit_rate_over_area(rng):
    n_cells, n_weeks = 50, 6
    week = np.repeat(np.arange(n_weeks), n_cells)
    n_events = rng.poisson(0.2, size=n_cells * n_weeks)
    y = (n_events > 0).astype(int)
    prob = np.clip(0.1 + 0.5 * y + rng.normal(0, 0.1, size=y.shape), 0, 1)

    m = evaluate(y, prob, n_events, week)
    assert set(m) >= {"roc_auc_weekly", "pr_auc", "brier", "ece", "hit_rate@5", "pai@20"}
    for pct in (5, 10, 15, 20):
        assert m[f"pai@{pct}"] == pytest.approx(m[f"hit_rate@{pct}"] / (pct / 100))
    assert m["roc_auc_weekly"] > 0.9
