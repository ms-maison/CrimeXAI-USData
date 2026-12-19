from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from tests.test_e1_baseline import HAVE_XGB

needs_xgb = pytest.mark.skipif(not HAVE_XGB, reason="xgboost cannot be loaded")


def toy_booster(rng, n=2000):
    import xgboost as xgb

    x = pd.DataFrame(
        {
            "signal": rng.normal(size=n),
            "weak": rng.normal(size=n),
            "noise": rng.normal(size=n),
            "unused": np.zeros(n),
        }
    )
    logit = 2.5 * x["signal"] + 0.5 * x["weak"] - 2
    y = rng.binomial(1, 1 / (1 + np.exp(-logit)))
    split = n * 3 // 4
    train = xgb.DMatrix(x.iloc[:split], label=y[:split])
    val = xgb.DMatrix(x.iloc[split:], label=y[split:])
    booster = xgb.train(
        {"objective": "binary:logistic", "max_depth": 3, "eta": 0.1, "seed": 0},
        train,
        num_boost_round=300,
        evals=[(val, "val")],
        early_stopping_rounds=10,
        verbose_eval=False,
    )
    return booster, x, y


def test_permutation_importance_by_hand():
    from crime_xai.xai.importance import permutation_importance

    x = np.array([[0.0, 5.0], [1.0, 5.0], [2.0, 5.0], [3.0, 5.0]])
    y = np.array([0, 0, 1, 1])
    drops = permutation_importance(
        lambda a: a[:, 0], x.copy(), lambda s: roc_auc_score(y, s), n_repeats=3, seed=0
    )
    assert drops.shape == (2, 3)
    # a constant column cannot change the score when shuffled
    np.testing.assert_array_equal(drops[1], 0)
    assert (drops[0] >= 0).all()


def test_permutation_importance_restores_the_input(rng):
    from crime_xai.xai.importance import permutation_importance

    x = rng.normal(size=(50, 3))
    before = x.copy()
    permutation_importance(lambda a: a.sum(axis=1), x, lambda s: float(s.mean()), 2, seed=0)
    np.testing.assert_array_equal(x, before)


def test_rank_agreement_by_hand():
    from crime_xai.xai.importance import rank_agreement

    table = pd.DataFrame(
        {"a": [4.0, 3.0, 2.0, 1.0], "b": [4.0, 3.0, 2.0, 1.0], "c": [1.0, 2.0, 3.0, 4.0]},
        index=list("pqrs"),
    )
    out = rank_agreement(table, top_k=2).set_index(["a", "b"])
    assert out.loc[("a", "b"), "spearman"] == pytest.approx(1.0)
    assert out.loc[("a", "c"), "spearman"] == pytest.approx(-1.0)
    # top-2 of a is {p, q}, of c is {r, s}
    assert out.loc[("a", "c"), "jaccard@2"] == 0.0


@needs_xgb
def test_tree_shap_rows_sum_to_the_margin(rng):
    import xgboost as xgb

    from crime_xai.xai.importance import iteration_range, tree_shap

    booster, x, _ = toy_booster(rng)
    shap = tree_shap(booster, x)
    margin = booster.predict(
        xgb.DMatrix(x), output_margin=True, iteration_range=iteration_range(booster)
    )
    assert shap.shape == (len(x), x.shape[1] + 1)
    np.testing.assert_allclose(shap.sum(axis=1), margin, atol=1e-4)
    np.testing.assert_array_equal(shap[:, 3], 0)


@needs_xgb
def test_gain_importance_uses_trees_up_to_best_iteration(rng):
    from crime_xai.xai.importance import gain_importance

    booster, x, _ = toy_booster(rng)
    table = gain_importance(booster, list(x.columns))
    assert booster.num_boosted_rounds() > booster.best_iteration + 1
    used = booster[: booster.best_iteration + 1].get_score(importance_type="total_gain")
    assert table.loc["signal", "total_gain"] == pytest.approx(used["signal"] / sum(used.values()))
    assert table["gain"].sum() == pytest.approx(1.0)
    assert table.loc["unused"].tolist() == [0.0, 0.0]
    assert table["total_gain"].idxmax() == "signal"


@needs_xgb
def test_methods_rank_the_signal_first(rng):
    from crime_xai.xai.importance import (
        gain_importance,
        iteration_range,
        permutation_importance,
        tree_shap,
    )

    booster, x, y = toy_booster(rng)
    rounds = iteration_range(booster)
    drops = permutation_importance(
        lambda a: booster.inplace_predict(a, iteration_range=rounds, predict_type="margin"),
        x.to_numpy(copy=True),
        lambda s: roc_auc_score(y, s),
        n_repeats=3,
        seed=0,
    )
    mean_abs = np.abs(tree_shap(booster, x)[:, :-1]).mean(axis=0)
    gain = gain_importance(booster, list(x.columns))["total_gain"].to_numpy()
    for scores in (drops.mean(axis=1), mean_abs, gain):
        assert np.argmax(scores) == 0
        assert scores[0] > scores[1] > scores[3]
