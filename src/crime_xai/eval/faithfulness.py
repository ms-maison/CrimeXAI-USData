"""Faithfulness of attributions: against a known answer, and by deletion and insertion."""

from __future__ import annotations

import numpy as np
import pandas as pd

from crime_xai.eval.agreement import row_jaccard, row_pearson, row_sign_agreement, row_spearman
from crime_xai.xai.local import Margin


def ground_truth_errors(est: np.ndarray, truth: np.ndarray, k: int) -> pd.DataFrame:
    """Per row: mean absolute error, Pearson and Spearman across features, top-k Jaccard and
    sign agreement on the top k features of the truth."""
    return pd.DataFrame(
        {
            "mae": np.abs(est - truth).mean(axis=1),
            "pearson": row_pearson(est, truth),
            "spearman": row_spearman(est, truth),
            f"jaccard@{k}": row_jaccard(est, truth, k),
            f"sign@{k}": row_sign_agreement(est, truth, k),
        }
    )


def removal_curves(
    f: Margin, x: np.ndarray, background: np.ndarray, order: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Deletion and insertion curves of each row, each of shape (n, F + 1).

    Deletion step s: the first s features of the row's order take the values of each
    background row and the margin is averaged over the background, so step 0 is f(x) and
    step F is the background mean. Insertion runs the other way: the first s features keep
    the row's values and the rest come from the background.
    """
    n, n_features = x.shape
    n_bg = len(background)
    deletion = np.empty((n, n_features + 1))
    insertion = np.empty((n, n_features + 1))
    for r in range(n):
        # mask[s, i]: feature i is among the first s of the order.
        rank = np.empty(n_features, dtype=np.int64)
        rank[order[r]] = np.arange(n_features)
        mask = np.arange(n_features + 1)[:, None] > rank[None, :]
        row = x[r][None, None, :]
        bg = background[None, :, :]
        deleted = np.where(mask[:, None, :], bg, row).reshape(-1, n_features)
        inserted = np.where(mask[:, None, :], row, bg).reshape(-1, n_features)
        deletion[r] = f(deleted).reshape(n_features + 1, n_bg).mean(axis=1)
        insertion[r] = f(inserted).reshape(n_features + 1, n_bg).mean(axis=1)
    return deletion, insertion


def curve_scores(deletion: np.ndarray, insertion: np.ndarray) -> pd.DataFrame:
    """Area under each curve as the mean margin over its steps (trapezoid on [0, 1]).
    A faithful order makes the deletion area small and the insertion area large."""

    def area(c: np.ndarray) -> np.ndarray:
        return (c[:, 1:] + c[:, :-1]).mean(axis=1) / 2

    d, i = area(deletion), area(insertion)
    return pd.DataFrame({"deletion": d, "insertion": i, "gap": i - d})
