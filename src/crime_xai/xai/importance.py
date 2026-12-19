"""Global importance as in Khalfa et al. (2025): gain, permutation and mean |SHAP|."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import spearmanr


def iteration_range(booster: xgb.Booster) -> tuple[int, int]:
    """Trees up to the early-stopping iteration, which is what the model predicts with."""
    return 0, booster.best_iteration + 1


def gain_importance(booster: xgb.Booster, features: list[str]) -> pd.DataFrame:
    """Mean and total split gain per feature, each normalised to sum to one; zero for features
    never split on."""
    # Early stopping keeps the trees grown after the best iteration; they are not used to
    # predict, so they are left out.
    used = booster[: booster.best_iteration + 1]
    out = pd.DataFrame(index=pd.Index(features, name="feature"))
    for kind in ("gain", "total_gain"):
        score = pd.Series(used.get_score(importance_type=kind), dtype=float)
        out[kind] = score.reindex(features).fillna(0.0) / score.sum()
    return out


def permutation_importance(
    predict: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray,
    metric: Callable[[np.ndarray], float],
    n_repeats: int,
    seed: int,
) -> np.ndarray:
    """Drop in `metric` after shuffling each column, shape (n_features, n_repeats).

    x has shape (n_samples, n_features) and is restored before returning.
    """
    rng = np.random.default_rng(seed)
    baseline = metric(predict(x))
    drops = np.empty((x.shape[1], n_repeats))
    for j in range(x.shape[1]):
        original = x[:, j].copy()
        for r in range(n_repeats):
            x[:, j] = rng.permutation(original)
            drops[j, r] = baseline - metric(predict(x))
        x[:, j] = original
    return drops


def tree_shap(booster: xgb.Booster, x: pd.DataFrame) -> np.ndarray:
    """TreeSHAP values on the margin scale, shape (n_samples, n_features + 1); the last column
    is the bias, and each row sums to the model's margin."""
    return booster.predict(
        xgb.DMatrix(x), pred_contribs=True, iteration_range=iteration_range(booster)
    )


def rank_agreement(table: pd.DataFrame, top_k: int) -> pd.DataFrame:
    """Spearman rho and top-k Jaccard between every pair of importance columns."""
    rows = []
    cols = list(table.columns)
    for i, a in enumerate(cols):
        for b in cols[i + 1 :]:
            top_a = set(table[a].nlargest(top_k).index)
            top_b = set(table[b].nlargest(top_k).index)
            rows.append(
                {
                    "a": a,
                    "b": b,
                    "spearman": float(spearmanr(table[a], table[b]).statistic),
                    f"jaccard@{top_k}": len(top_a & top_b) / len(top_a | top_b),
                }
            )
    return pd.DataFrame(rows)
