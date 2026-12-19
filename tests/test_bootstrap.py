from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from crime_xai.eval.bootstrap import (
    RankedRows,
    paired_bootstrap,
    summarise,
    week_counts,
    weekly_table,
    weighted_means,
)
from crime_xai.eval.metrics import evaluate, hit_rates, mean_weekly_roc_auc, weekly_hit_rates


def toy_weeks(rng, n_weeks=12, n_cells=60):
    week = np.repeat(np.arange(n_weeks), n_cells)
    risk = rng.normal(size=week.size)
    n_events = rng.binomial(2, 1 / (1 + np.exp(-(2 * risk - 3))))
    y = (n_events > 0).astype(np.int8)
    score = 1 / (1 + np.exp(-(risk + rng.normal(size=week.size) - 3)))
    return y, score, n_events, week


def test_weekly_hit_rates_average_to_hit_rates(rng):
    _, score, n_events, week = toy_weeks(rng)
    weekly = weekly_hit_rates(score, n_events, week, (0.05, 0.2))
    expected = hit_rates(score, n_events, week, (0.05, 0.2))
    assert weekly.mean().to_dict() == pytest.approx(expected)


def test_weekly_hit_rates_leave_weeks_without_events_undefined():
    score = np.array([0.9, 0.1, 0.9, 0.1])
    n_events = np.array([1, 0, 0, 0])
    week = np.array([0, 0, 1, 1])
    weekly = weekly_hit_rates(score, n_events, week, (0.5,))
    assert weekly.loc[0, 0.5] == 1.0
    assert np.isnan(weekly.loc[1, 0.5])


def test_weekly_table_means_match_evaluate(rng):
    y, score, n_events, week = toy_weeks(rng)
    table = weekly_table(y, score, n_events, week)
    metrics = evaluate(y, score, n_events, week)
    assert table["roc_auc_weekly"].mean() == pytest.approx(mean_weekly_roc_auc(y, score, week))
    for col in ("hit_rate@5", "hit_rate@10", "hit_rate@15", "hit_rate@20"):
        assert table[col].mean() == pytest.approx(metrics[col])


@pytest.mark.parametrize("ties", [False, True])
def test_ranked_rows_average_precision_matches_sklearn(rng, ties):
    y = rng.binomial(1, 0.1, 500)
    score = rng.normal(size=500) + y
    if ties:
        score = np.round(score, 1)
    weight = rng.integers(0, 4, 500).astype(float)
    ranked = RankedRows(y, score)
    assert ranked.average_precision(weight) == pytest.approx(
        average_precision_score(y, score, sample_weight=weight), rel=1e-10
    )
    assert ranked.average_precision(np.ones(500)) == pytest.approx(
        average_precision_score(y, score), rel=1e-10
    )


def test_ranked_rows_average_precision_is_nan_without_weighted_positives():
    ranked = RankedRows(np.array([1, 0, 0]), np.array([0.9, 0.5, 0.1]))
    assert np.isnan(ranked.average_precision(np.array([0.0, 1.0, 1.0])))


def test_week_counts_draw_every_replicate_to_full_length():
    counts = week_counts(n_weeks=7, n_boot=50, seed=1)
    assert counts.shape == (50, 7)
    assert (counts.sum(axis=1) == 7).all()
    np.testing.assert_array_equal(counts, week_counts(7, 50, seed=1))


def test_weighted_means_by_hand():
    values = np.array([0.5, np.nan, 1.0])
    counts = np.array([[1, 1, 1], [2, 1, 0], [0, 3, 0]])
    out = weighted_means(values, counts)
    # row 0: (0.5 + 1.0) / 2; row 1: only week 0 defined; row 2: no defined week drawn
    assert out[0] == pytest.approx(0.75)
    assert out[1] == pytest.approx(0.5)
    assert np.isnan(out[2])


def test_paired_bootstrap_point_estimates_match_evaluate(rng):
    y, score, n_events, week = toy_weeks(rng)
    point, reps = paired_bootstrap(y, {"m": score}, n_events, week, n_boot=20, seed=0)
    metrics = evaluate(y, score, n_events, week)
    for metric, value in point["m"].items():
        assert value == pytest.approx(metrics[metric])
    assert set(reps) == set(point["m"])
    assert reps["pr_auc"].shape == (20, 1)


def test_summarise_gives_zero_difference_for_identical_models(rng):
    y, score, n_events, week = toy_weeks(rng)
    point, reps = paired_bootstrap(
        y, {"a": score, "b": score.copy()}, n_events, week, n_boot=50, seed=0
    )
    table = summarise(point, reps, reference="a")
    b = table.loc[table["model"] == "b"]
    assert np.allclose(b[["diff", "diff_ci_low", "diff_ci_high"]], 0)
    assert (b["share_not_better"] == 1.0).all()
    assert table.loc[table["model"] == "a", "share_not_better"].isna().all()


def test_summarise_separates_a_clearly_better_model(rng):
    y, score, n_events, week = toy_weeks(rng, n_weeks=30)
    noisy = score + rng.normal(scale=3.0, size=score.size)
    point, reps = paired_bootstrap(
        y, {"good": score, "noisy": noisy}, n_events, week, n_boot=200, seed=0
    )
    table = summarise(point, reps, reference="noisy").set_index(["model", "metric"])
    row = table.loc[("good", "roc_auc_weekly")]
    assert row["diff_ci_low"] > 0
    assert row["share_not_better"] == 0
    assert row["ci_low"] <= row["estimate"] <= row["ci_high"]
