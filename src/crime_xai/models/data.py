from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

# Panel columns that identify a row or hold the target; everything else is a model input.
NOT_FEATURES = ("cell_id", "week", "week_start", "split", "n_events", "y", "city_share")


def feature_columns(panel: pd.DataFrame) -> list[str]:
    return [c for c in panel.columns if c not in NOT_FEATURES]


@dataclass
class Split:
    x: pd.DataFrame
    cell_id: np.ndarray
    y: np.ndarray
    n_events: np.ndarray
    week: np.ndarray
    city_share: np.ndarray

    def subset(self, mask: np.ndarray) -> Split:
        return Split(
            self.x.loc[mask],
            self.cell_id[mask],
            self.y[mask],
            self.n_events[mask],
            self.week[mask],
            self.city_share[mask],
        )


def load_splits(path: Path) -> dict[str, Split]:
    panel = pd.read_parquet(path)
    features = feature_columns(panel)
    out = {}
    for name, part in panel.groupby("split", sort=False):
        part = part.reset_index(drop=True)
        out[str(name)] = Split(
            x=part[features].astype(np.float32),
            cell_id=part["cell_id"].to_numpy(),
            y=part["y"].to_numpy(dtype=np.int8),
            n_events=part["n_events"].to_numpy(),
            week=part["week"].to_numpy(),
            city_share=part["city_share"].to_numpy(),
        )
    return out
