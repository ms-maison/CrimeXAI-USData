"""Agreement between attributions: global rankings and row-by-row explanations."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, rankdata, spearmanr


def global_agreement(table: pd.DataFrame, top_k: int) -> pd.DataFrame:
    """Spearman rho, Kendall tau and top-k Jaccard between every pair of columns of a
    features x methods table of global importance."""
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
                    "kendall": float(kendalltau(table[a], table[b]).statistic),
                    f"jaccard@{top_k}": len(top_a & top_b) / len(top_a | top_b),
                }
            )
    return pd.DataFrame(rows)


def row_pearson(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pearson correlation of the two attributions of each row, across features."""
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    den = np.sqrt((a**2).sum(axis=1) * (b**2).sum(axis=1))
    return np.divide((a * b).sum(axis=1), den, out=np.full(len(a), np.nan), where=den > 0)


def row_spearman(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Spearman correlation of the two attributions of each row, across features."""
    return row_pearson(rankdata(a, axis=1), rankdata(b, axis=1))


def top_k(a: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k largest |a| of each row, shape (n, k)."""
    return np.argsort(-np.abs(a), axis=1, kind="stable")[:, :k]


def row_jaccard(a: np.ndarray, b: np.ndarray, k: int) -> np.ndarray:
    """Jaccard index of the top-k features by |attribution| of each row."""
    ta, tb = top_k(a, k), top_k(b, k)
    inter = np.array([len(np.intersect1d(x, y)) for x, y in zip(ta, tb, strict=True)])
    return inter / (2 * k - inter)


def row_sign_agreement(est: np.ndarray, ref: np.ndarray, k: int) -> np.ndarray:
    """Share of the reference's top-k features (by |ref|) where est has the same sign."""
    idx = top_k(ref, k)
    s_ref = np.sign(np.take_along_axis(ref, idx, axis=1))
    s_est = np.sign(np.take_along_axis(est, idx, axis=1))
    return (s_ref == s_est).mean(axis=1)


def local_agreement(a: np.ndarray, b: np.ndarray, k: int) -> pd.DataFrame:
    """Per-row Spearman, top-k Jaccard and sign agreement (on b's top k) of two attributions."""
    return pd.DataFrame(
        {
            "spearman": row_spearman(a, b),
            f"jaccard@{k}": row_jaccard(a, b, k),
            f"sign@{k}": row_sign_agreement(a, b, k),
        }
    )
