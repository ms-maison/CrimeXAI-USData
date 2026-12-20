"""Crime-history features on a (n_cells, n_weeks) count panel.

Every feature at week t is computed from weeks strictly before t.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from crime_xai.config import HistoryFeatureSpec


def weekly_counts(
    cell_ids: np.ndarray, weeks: np.ndarray, n_cells: int, n_weeks: int
) -> np.ndarray:
    valid = (cell_ids >= 0) & (cell_ids < n_cells) & (weeks >= 0) & (weeks < n_weeks)
    counts = np.zeros((n_cells, n_weeks), dtype=np.int32)
    np.add.at(counts, (cell_ids[valid], weeks[valid]), 1)
    return counts


def trailing_sum(counts: np.ndarray, window: int) -> np.ndarray:
    """out[:, t] = counts[:, t - window : t].sum(axis=1)."""
    if window < 1:
        raise ValueError("window must be >= 1")
    n_weeks = counts.shape[1]
    cum = np.zeros((counts.shape[0], n_weeks + 1), dtype=np.int64)
    np.cumsum(counts, axis=1, out=cum[:, 1:])
    t = np.arange(n_weeks)
    return cum[:, t] - cum[:, np.maximum(t - window, 0)]


def _centered_window_sum(a: np.ndarray, radius: int, axis: int) -> np.ndarray:
    pad = [(0, 0)] * a.ndim
    pad[axis] = (radius + 1, radius)
    cum = np.cumsum(np.pad(a, pad), axis=axis)
    idx = np.arange(a.shape[axis])
    return np.take(cum, idx + 2 * radius + 1, axis=axis) - np.take(cum, idx, axis=axis)


def _box_sum(dense: np.ndarray, radius: int) -> np.ndarray:
    return _centered_window_sum(_centered_window_sum(dense, radius, 0), radius, 1)


def ring_sum(counts: np.ndarray, lookup: np.ndarray, radius: int) -> np.ndarray:
    """Sum over cells at Chebyshev distance exactly `radius` from each cell."""
    if radius < 1:
        raise ValueError("radius must be >= 1")
    rows, cols = np.nonzero(lookup >= 0)
    ids = lookup[rows, cols]
    dense = np.zeros((*lookup.shape, counts.shape[1]), dtype=np.int64)
    dense[rows, cols] = counts[ids]
    ring = _box_sum(dense, radius) - _box_sum(dense, radius - 1)
    out = np.empty_like(counts, dtype=np.int64)
    out[ids] = ring[rows, cols]
    return out


def history_features(
    counts: np.ndarray, lookup: np.ndarray, spec: HistoryFeatureSpec
) -> dict[str, np.ndarray]:
    features = {f"lag_{k}w": trailing_sum(counts, k) for k in spec.lag_weeks}
    for d, weeks in spec.ring_weeks.items():
        ring = ring_sum(counts, lookup, d)
        for k in weeks:
            features[f"ring{d}_{k}w"] = trailing_sum(ring, k)
    if spec.history_mean:
        # Week 0 has no history; the panel starts max_lookback weeks later anyway.
        before = np.cumsum(counts, axis=1) - counts
        features["hist_mean"] = before / np.maximum(np.arange(counts.shape[1]), 1)
    return features


def expanding_mean(counts: np.ndarray, prior_total: np.ndarray, prior_weeks: int) -> np.ndarray:
    """Mean weekly count of each cell over every week before t, shape (n_cells, n_weeks).

    prior_total holds each cell's events in the prior_weeks weeks before column 0.
    """
    before = np.cumsum(counts, axis=1) - counts
    return (prior_total[:, None] + before) / (prior_weeks + np.arange(counts.shape[1]))


def history_mean(
    panel: pd.DataFrame, lag_column: str = "lag_52w", lag_weeks: int = 52
) -> pd.Series:
    """expanding_mean for a full cell-week panel, aligned with its rows.

    The history before the first panel week is the lag column at that week, so nothing beyond
    the panel itself is needed.
    """
    counts = panel.pivot(index="cell_id", columns="week", values="n_events").sort_index(axis=1)
    if counts.isna().any().any():
        raise ValueError("panel is not a full cell x week grid")
    first = panel.loc[panel["week"] == counts.columns[0]].set_index("cell_id")[lag_column]
    mean = expanding_mean(counts.to_numpy(), first.loc[counts.index].to_numpy(), lag_weeks)
    wide = pd.DataFrame(mean, index=counts.index, columns=counts.columns)
    keys = pd.MultiIndex.from_arrays([panel["cell_id"], panel["week"]])
    return pd.Series(wide.stack().reindex(keys).to_numpy(), index=panel.index, name="hist_mean")
