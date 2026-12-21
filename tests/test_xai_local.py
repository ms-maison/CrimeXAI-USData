from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

from crime_xai.eval.agreement import (
    global_agreement,
    local_agreement,
    row_jaccard,
    row_sign_agreement,
    row_spearman,
)
from crime_xai.eval.faithfulness import curve_scores, ground_truth_errors, removal_curves
from crime_xai.xai.ale import ale_1d, ale_edges, binned_mean, curve_agreement
from crime_xai.xai.local import additive_attribution

SHAPES = (np.square, np.sin, lambda v: 0.5 * v, np.tanh)


def additive(x: np.ndarray) -> np.ndarray:
    return np.column_stack([g(x[:, i]) for i, g in enumerate(SHAPES)])


def margin(x: np.ndarray) -> np.ndarray:
    return additive(x).sum(axis=1) + 0.3


@pytest.fixture
def data(rng):
    return rng.normal(size=(300, 4)), rng.normal(size=(40, 4))


def test_kernel_shap_recovers_the_exact_attribution_of_an_additive_model(data):
    pytest.importorskip("shap")
    from crime_xai.xai.local import kernel_shap

    x, bg = data
    truth = additive_attribution(additive(x[:5]), additive(bg))
    est = kernel_shap(margin, x[:5], bg, nsamples=200, l1_reg=False, seed=1)
    np.testing.assert_allclose(est, truth, atol=1e-6)
    np.testing.assert_allclose(est.sum(1), margin(x[:5]) - margin(bg).mean(), atol=1e-6)


def test_lime_continuous_is_on_the_margin_scale_for_a_linear_model(data):
    pytest.importorskip("lime")
    from crime_xai.xai.local import lime_attributions

    x, _ = data
    w = np.array([1.0, -2.0, 0.5, 0.0])
    est = lime_attributions(lambda a: a @ w, x[:4], x, list("abcd"), False, 3000, seed=0)
    truth = w * (x[:4] - x.mean(axis=0))
    np.testing.assert_allclose(est, truth, atol=0.05)
    quartile = lime_attributions(lambda a: a @ w, x[:4], x, list("abcd"), True, 3000, seed=0)
    assert quartile.shape == (4, 4)
    assert np.all(np.sign(quartile[:, 1]) == -np.sign(x[:4, 1] - np.median(x[:, 1])))


def test_lime_and_kernel_shap_repeat_with_the_same_seed(data):
    pytest.importorskip("shap")
    pytest.importorskip("lime")
    from crime_xai.xai.local import kernel_shap, lime_attributions

    x, bg = data
    a = lime_attributions(margin, x[:3], x, list("abcd"), True, 500, seed=3)
    b = lime_attributions(margin, x[:3], x, list("abcd"), True, 500, seed=3)
    np.testing.assert_array_equal(a, b)
    k1 = kernel_shap(margin, x[:3], bg, nsamples=10, l1_reg=False, seed=3)
    np.testing.assert_array_equal(
        k1, kernel_shap(margin, x[:3], bg, nsamples=10, l1_reg=False, seed=3)
    )


def test_ale_of_an_additive_model_is_its_shape_function(data):
    x, _ = data
    edges = ale_edges(x[:, 0], 16)
    ale = ale_1d(margin, x, 0, edges)
    shape = np.square(edges)
    weight = (ale["rows"].to_numpy() + np.append(ale["rows"].to_numpy()[1:], 0)) / 2
    agreement = curve_agreement(ale["value"].to_numpy(), shape, weight)
    assert agreement["corr"] == pytest.approx(1.0)
    assert agreement["rmse"] == pytest.approx(0.0, abs=1e-9)
    assert ale["rows"].sum() == len(x)


def test_ale_edges_of_a_discrete_feature_are_its_values():
    np.testing.assert_array_equal(ale_edges(np.array([0, 0, 1, 1, 2, 2, 2.0]), 32), [0, 1, 2])


def test_binned_mean_puts_rows_at_the_upper_edge():
    edges = np.array([0.0, 1.0, 2.0, 3.0])
    out = binned_mean(np.array([0.0, 0.5, 1.0, 2.5]), np.array([9.0, 1.0, 3.0, 5.0]), edges)
    np.testing.assert_array_equal(out, [9.0, 2.0, np.nan, 5.0])


def test_curve_agreement_ignores_a_constant_shift_and_empty_points():
    a = np.array([0.0, 1.0, 4.0, np.nan])
    r = curve_agreement(a, a + 3, np.array([1.0, 2.0, 1.0, 5.0]))
    assert r == {"corr": pytest.approx(1.0), "rmse": pytest.approx(0.0), "points": 3}


def test_row_metrics_match_their_definitions(rng):
    a, b = rng.normal(size=(6, 8)), rng.normal(size=(6, 8))
    expected = [spearmanr(x, y).statistic for x, y in zip(a, b, strict=True)]
    np.testing.assert_allclose(row_spearman(a, b), expected)
    np.testing.assert_array_equal(row_jaccard(a, a, 3), 1.0)
    assert row_jaccard(np.array([[3.0, 2, 1, 0]]), np.array([[0.0, 1, 2, 3]]), 2)[0] == 0
    ref = np.array([[5.0, -4.0, 0.1, 0.0]])
    assert row_sign_agreement(np.array([[1.0, 1.0, -1.0, 0]]), ref, 2)[0] == 0.5
    table = local_agreement(a, b, 3)
    assert list(table.columns) == ["spearman", "jaccard@3", "sign@3"]


def test_global_agreement_has_one_row_per_pair():
    t = pd.DataFrame({"a": [3.0, 2, 1], "b": [3.0, 2, 1], "c": [1.0, 2, 3]}, index=list("xyz"))
    g = global_agreement(t, 1)
    assert len(g) == 3
    first = g.iloc[0]
    assert (first["spearman"], first["kendall"], first["jaccard@1"]) == (1.0, 1.0, 1.0)
    assert g.iloc[1]["spearman"] == -1.0


def test_ground_truth_errors_are_zero_for_the_truth(rng):
    t = rng.normal(size=(5, 6))
    e = ground_truth_errors(t, t, 3)
    np.testing.assert_allclose(e[["mae"]].to_numpy(), 0.0)
    np.testing.assert_allclose(e[["pearson", "spearman", "jaccard@3", "sign@3"]].to_numpy(), 1.0)


def test_removal_curves_run_from_the_row_to_the_background(data):
    x, bg = data
    truth = additive_attribution(additive(x[:4]), additive(bg))
    order = np.argsort(-truth, axis=1)
    d, i = removal_curves(margin, x[:4], bg, order)
    assert d.shape == i.shape == (4, 5)
    np.testing.assert_allclose(d[:, 0], margin(x[:4]))
    np.testing.assert_allclose(d[:, -1], margin(bg).mean())
    np.testing.assert_allclose(i[:, 0], margin(bg).mean())
    np.testing.assert_allclose(i[:, -1], margin(x[:4]))
    # Additive model, exact order: deletion takes the largest contributions out first.
    np.testing.assert_allclose(np.diff(d, axis=1), -np.take_along_axis(truth, order, 1))
    s = curve_scores(d, i)
    assert (
        s["gap"] >= curve_scores(*removal_curves(margin, x[:4], bg, order[:, ::-1]))["gap"]
    ).all()
