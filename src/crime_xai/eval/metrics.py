"""Predictive metrics for cell-week forecasts.

Hit rate and PAI follow Khalfa et al. (2025): per week, flag the top-scored cells covering a
fraction of the study area, count the share of that week's burglaries they capture, then
average over weeks. Cells are assumed to have equal area.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

AREA_FRACTIONS = (0.05, 0.10, 0.15, 0.20)


def weekly_roc_auc(y: np.ndarray, score: np.ndarray, week: np.ndarray) -> pd.Series:
    """ROC-AUC of each week, NaN for weeks with a single class."""
    df = pd.DataFrame({"y": y, "score": score, "week": week})
    return pd.Series(
        {
            w: roc_auc_score(g["y"], g["score"]) if g["y"].nunique() == 2 else np.nan
            for w, g in df.groupby("week")
        },
        dtype=float,
    )


def mean_weekly_roc_auc(y: np.ndarray, score: np.ndarray, week: np.ndarray) -> float:
    """ROC-AUC averaged over weeks that contain both classes."""
    aucs = weekly_roc_auc(y, score, week).dropna()
    return float(aucs.mean()) if len(aucs) else float("nan")


def weekly_hit_rates(
    score: np.ndarray,
    n_events: np.ndarray,
    week: np.ndarray,
    area_fractions: Sequence[float] = AREA_FRACTIONS,
) -> pd.DataFrame:
    """Share of each week's events captured per area fraction, shape (n_weeks, n_fractions);
    NaN for weeks without events."""
    df = pd.DataFrame({"score": score, "n_events": n_events, "week": week})
    by_week = df.groupby("week")
    rank = by_week["score"].rank(method="first", ascending=False).to_numpy()
    n_cells = by_week["score"].transform("size").to_numpy()
    weekly_total = by_week["n_events"].sum()

    out = {}
    for frac in area_fractions:
        k = np.maximum(np.rint(frac * n_cells), 1)
        captured = df["n_events"].where(rank <= k, 0).groupby(df["week"]).sum()
        out[frac] = (captured / weekly_total).where(weekly_total > 0)
    return pd.DataFrame(out)


def hit_rates(
    score: np.ndarray,
    n_events: np.ndarray,
    week: np.ndarray,
    area_fractions: Sequence[float] = AREA_FRACTIONS,
) -> dict[float, float]:
    weekly = weekly_hit_rates(score, n_events, week, area_fractions)
    return {frac: float(weekly[frac].mean()) for frac in area_fractions}


def expected_calibration_error(
    y: np.ndarray, prob: np.ndarray, n_bins: int = 10, strategy: str = "quantile"
) -> float:
    """Bin-size-weighted mean |observed rate - mean predicted probability|.

    Quantile bins are the default because with ~1-2% positives almost every prediction
    falls into the lowest uniform bin.
    """
    y = np.asarray(y, dtype=float)
    prob = np.asarray(prob, dtype=float)
    if strategy == "uniform":
        edges = np.linspace(0.0, 1.0, n_bins + 1)
    elif strategy == "quantile":
        edges = np.unique(np.quantile(prob, np.linspace(0.0, 1.0, n_bins + 1)))
    else:
        raise ValueError(f"unknown strategy: {strategy}")
    bins = np.clip(np.searchsorted(edges, prob, side="right") - 1, 0, len(edges) - 2)
    ece = 0.0
    for b in np.unique(bins):
        in_bin = bins == b
        ece += in_bin.mean() * abs(y[in_bin].mean() - prob[in_bin].mean())
    return float(ece)


def evaluate(
    y: np.ndarray,
    prob: np.ndarray,
    n_events: np.ndarray,
    week: np.ndarray,
    area_fractions: Sequence[float] = AREA_FRACTIONS,
) -> dict[str, float]:
    metrics = {
        "roc_auc_weekly": mean_weekly_roc_auc(y, prob, week),
        "roc_auc_pooled": float(roc_auc_score(y, prob)),
        "pr_auc": float(average_precision_score(y, prob)),
        "brier": float(brier_score_loss(y, prob)),
        "ece": expected_calibration_error(y, prob),
    }
    for frac, hr in hit_rates(prob, n_events, week, area_fractions).items():
        pct = round(frac * 100)
        metrics[f"hit_rate@{pct}"] = hr
        metrics[f"pai@{pct}"] = hr / frac
    return metrics
