from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression


class Platt:
    """Logistic map from raw margins to probabilities, fitted on held-out data."""

    def fit(self, margin: np.ndarray, y: np.ndarray) -> Platt:
        self.model = LogisticRegression(C=1e6, max_iter=1000).fit(margin.reshape(-1, 1), y)
        return self

    def predict(self, margin: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(margin.reshape(-1, 1))[:, 1]
