"""First-order accumulated local effects (Apley and Zhu 2020) on quantile bins."""

from __future__ import annotations

import numpy as np
import pandas as pd

from crime_xai.xai.local import Margin


def ale_edges(values: np.ndarray, n_bins: int) -> np.ndarray:
    """Distinct quantiles of a feature; a feature with few values gets one edge per value."""
    return np.unique(np.quantile(values, np.linspace(0, 1, n_bins + 1), method="inverted_cdf"))


def ale_1d(f: Margin, x: np.ndarray, j: int, edges: np.ndarray) -> pd.DataFrame:
    """ALE of feature j at each edge, centred so its mean over the rows of x is zero.

    Row r in bin k (edges[k-1] < x_j <= edges[k], the first bin closed on the left) adds
    f(x_r with x_j = edges[k]) - f(x_r with x_j = edges[k-1]) to the effect of bin k.
    """
    v = x[:, j]
    k = np.clip(np.searchsorted(edges, v, side="left"), 1, len(edges) - 1)
    hi, lo = x.copy(), x.copy()
    hi[:, j], lo[:, j] = edges[k], edges[k - 1]
    diff = f(hi) - f(lo)
    n_bins = len(edges) - 1
    counts = np.bincount(k - 1, minlength=n_bins)
    sums = np.bincount(k - 1, weights=diff, minlength=n_bins)
    local = np.divide(sums, counts, out=np.zeros(n_bins), where=counts > 0)
    ale = np.concatenate([[0.0], np.cumsum(local)])
    # Each bin is represented by the mean of the ALE at its two edges, weighted by its rows.
    mid = (ale[1:] + ale[:-1]) / 2
    ale -= (mid * counts).sum() / counts.sum()
    return pd.DataFrame({"x": edges, "value": ale, "rows": np.concatenate([[0], counts])})


def binned_mean(values: np.ndarray, attribution: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Mean attribution of the rows of each ALE bin, at the upper edge; NaN for empty bins.
    The first edge gets the rows equal to it."""
    k = np.clip(np.searchsorted(edges, values, side="left"), 0, len(edges) - 1)
    counts = np.bincount(k, minlength=len(edges))
    sums = np.bincount(k, weights=attribution, minlength=len(edges))
    return np.divide(sums, counts, out=np.full(len(edges), np.nan), where=counts > 0)


def curve_agreement(a: np.ndarray, b: np.ndarray, weights: np.ndarray) -> dict:
    """Weighted Pearson correlation and RMSE of two curves on the same points, each centred
    on its weighted mean first; points where either curve is NaN or the weight is zero are
    dropped."""
    ok = np.isfinite(a) & np.isfinite(b) & (weights > 0)
    w = weights[ok] / weights[ok].sum()
    a = a[ok] - (w * a[ok]).sum()
    b = b[ok] - (w * b[ok]).sum()
    sa, sb = np.sqrt((w * a**2).sum()), np.sqrt((w * b**2).sum())
    corr = float((w * a * b).sum() / (sa * sb)) if sa > 0 and sb > 0 else float("nan")
    return {"corr": corr, "rmse": float(np.sqrt((w * (a - b) ** 2).sum())), "points": int(ok.sum())}
