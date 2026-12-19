"""Crime-history features on a (n_cells, n_weeks) count panel.

Every feature at week t is computed from weeks strictly before t.
"""

from __future__ import annotations

import numpy as np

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
    for d in spec.rings:
        ring = ring_sum(counts, lookup, d)
        for k in spec.ring_weeks:
            features[f"ring{d}_{k}w"] = trailing_sum(ring, k)
    return features
