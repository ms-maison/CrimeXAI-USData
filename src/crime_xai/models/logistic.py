from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler


def skewed_columns(x: pd.DataFrame, threshold: float) -> list[str]:
    """Non-negative columns whose skewness exceeds `threshold`; counts, distances and
    densities are long-tailed and dominate a linear model unless logged."""
    nonneg = x.columns[(x.min() >= 0).to_numpy()]
    skew = x[nonneg].skew()
    return list(skew.index[skew > threshold])


def fit_logistic(
    x: pd.DataFrame, y: np.ndarray, c: float, max_iter: int, log_skew: float, seed: int
) -> Pipeline:
    logged = skewed_columns(x, log_skew)
    transform = ColumnTransformer(
        [("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one"), logged)],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )
    model = make_pipeline(
        transform,
        StandardScaler(),
        LogisticRegression(C=c, max_iter=max_iter, random_state=seed),
    )
    return model.fit(x, y)
