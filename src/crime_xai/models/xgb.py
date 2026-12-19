from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression


def undersample(y: np.ndarray, negatives_per_positive: float, seed: int) -> np.ndarray:
    """Row indices of all positives plus a random draw of negatives, in original order."""
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    n_neg = min(len(neg), round(len(pos) * negatives_per_positive))
    return np.sort(np.concatenate([pos, rng.choice(neg, n_neg, replace=False)]))


def matrices(
    x_train: pd.DataFrame, y_train: np.ndarray, x_val: pd.DataFrame, y_val: np.ndarray
) -> tuple[xgb.QuantileDMatrix, xgb.QuantileDMatrix]:
    """Quantised train and val matrices; built once and reused across tuning trials."""
    train = xgb.QuantileDMatrix(x_train, label=y_train)
    return train, xgb.QuantileDMatrix(x_val, label=y_val, ref=train)


def train_booster(
    params: dict,
    train: xgb.DMatrix,
    val: xgb.DMatrix,
    num_boost_round: int,
    early_stopping_rounds: int,
    callbacks: list[xgb.callback.TrainingCallback] | None = None,
) -> xgb.Booster:
    return xgb.train(
        params,
        train,
        num_boost_round=num_boost_round,
        evals=[(val, "val")],
        early_stopping_rounds=early_stopping_rounds,
        callbacks=callbacks,
        verbose_eval=False,
    )


def fit_xgb(
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    x_val: pd.DataFrame,
    y_val: np.ndarray,
    params: dict,
    num_boost_round: int,
    early_stopping_rounds: int,
) -> xgb.Booster:
    train, val = matrices(x_train, y_train, x_val, y_val)
    return train_booster(params, train, val, num_boost_round, early_stopping_rounds)


def predict_margin(booster: xgb.Booster, x: pd.DataFrame) -> np.ndarray:
    return booster.predict(
        xgb.DMatrix(x), output_margin=True, iteration_range=(0, booster.best_iteration + 1)
    )


class Platt:
    """Logistic map from raw margins to probabilities, fitted on held-out data."""

    def fit(self, margin: np.ndarray, y: np.ndarray) -> Platt:
        self.model = LogisticRegression(C=1e6, max_iter=1000).fit(margin.reshape(-1, 1), y)
        return self

    def predict(self, margin: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(margin.reshape(-1, 1))[:, 1]
