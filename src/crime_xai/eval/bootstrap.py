"""Paired bootstrap over test weeks.

Weeks are resampled as whole blocks, so the dependence between cells of the same week stays
inside each draw. All models are scored on the same draws, which gives intervals for the
differences between models as well as for each model.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from crime_xai.eval.metrics import AREA_FRACTIONS, weekly_hit_rates, weekly_roc_auc


def weekly_table(
    y: np.ndarray,
    score: np.ndarray,
    n_events: np.ndarray,
    week: np.ndarray,
    area_fractions: Sequence[float] = AREA_FRACTIONS,
) -> pd.DataFrame:
    """Per-week ROC-AUC and hit rates, one row per week in sorted order."""
    table = weekly_hit_rates(score, n_events, week, area_fractions)
    table.columns = [f"hit_rate@{round(f * 100)}" for f in area_fractions]
    table.insert(0, "roc_auc_weekly", weekly_roc_auc(y, score, week))
    return table.sort_index()


def week_counts(n_weeks: int, n_boot: int, seed: int) -> np.ndarray:
    """How often each week is drawn in each replicate, shape (n_boot, n_weeks)."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_weeks, np.full(n_weeks, 1 / n_weeks), size=n_boot)


def weighted_means(values: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Mean over the defined weeks of each replicate; values (n_weeks,), counts (n_boot, n_weeks)."""
    defined = ~np.isnan(values)
    drawn = counts[:, defined].sum(axis=1)
    with np.errstate(invalid="ignore"):
        return counts[:, defined] @ values[defined] / drawn


class RankedRows:
    """Rows sorted once by descending score, so average precision under any row weights is a
    cumulative sum. Agrees with sklearn's average_precision_score with sample_weight."""

    def __init__(self, y: np.ndarray, score: np.ndarray):
        order = np.argsort(-score, kind="stable")
        self.order = order
        self.y = y[order].astype(float)
        # Precision and recall are read only at the last row of each run of tied scores.
        self.threshold_end = np.r_[np.flatnonzero(np.diff(score[order])), len(score) - 1]

    def average_precision(self, row_weight: np.ndarray) -> float:
        """`row_weight` is in the original row order."""
        w = row_weight[self.order]
        tp = np.cumsum(w * self.y)[self.threshold_end]
        fp = np.cumsum(w * (1 - self.y))[self.threshold_end]
        if tp[-1] == 0:
            return float("nan")
        precision = tp / np.maximum(tp + fp, np.finfo(float).tiny)
        recall_step = np.diff(np.r_[0.0, tp]) / tp[-1]
        return float(np.sum(recall_step * precision))


def paired_bootstrap(
    y: np.ndarray,
    scores: dict[str, np.ndarray],
    n_events: np.ndarray,
    week: np.ndarray,
    n_boot: int,
    seed: int,
    area_fractions: Sequence[float] = AREA_FRACTIONS,
) -> tuple[dict[str, dict[str, float]], dict[str, pd.DataFrame]]:
    """Point estimates {model: {metric: value}} and replicates {metric: (n_boot, n_models)}."""
    _, week_index = np.unique(week, return_inverse=True)
    counts = week_counts(week_index.max() + 1, n_boot, seed)
    point: dict[str, dict[str, float]] = {}
    reps: dict[str, dict[str, np.ndarray]] = {}
    for name, score in scores.items():
        table = weekly_table(y, score, n_events, week, area_fractions)
        point[name] = {m: float(table[m].mean()) for m in table.columns}
        for m in table.columns:
            reps.setdefault(m, {})[name] = weighted_means(table[m].to_numpy(), counts)
        ranked = RankedRows(y, score)
        point[name]["pr_auc"] = ranked.average_precision(np.ones(len(y)))
        reps.setdefault("pr_auc", {})[name] = np.array(
            [ranked.average_precision(c[week_index]) for c in counts]
        )
    return point, {m: pd.DataFrame(r) for m, r in reps.items()}


def summarise(
    point: dict[str, dict[str, float]],
    replicates: dict[str, pd.DataFrame],
    reference: str,
    level: float = 0.95,
) -> pd.DataFrame:
    """Percentile interval per model and metric, and the difference from `reference` with its
    interval and the share of replicates in which the model does not beat the reference."""
    lo, hi = (1 - level) / 2, 1 - (1 - level) / 2
    rows = []
    for metric, reps in replicates.items():
        for name in reps.columns:
            diff = reps[name] - reps[reference]
            rows.append(
                {
                    "model": name,
                    "metric": metric,
                    "estimate": point[name][metric],
                    "ci_low": reps[name].quantile(lo),
                    "ci_high": reps[name].quantile(hi),
                    "diff": point[name][metric] - point[reference][metric],
                    "diff_ci_low": diff.quantile(lo),
                    "diff_ci_high": diff.quantile(hi),
                    "share_not_better": np.nan if name == reference else float((diff <= 0).mean()),
                }
            )
    return pd.DataFrame(rows)
