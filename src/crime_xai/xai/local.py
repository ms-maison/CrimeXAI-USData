"""Local attributions: KernelSHAP and LIME as packaged by `shap` and `lime`, and the exact
attribution of an additive model.

Every explainer works on a margin function f(x) -> logit, x of shape (n, n_features) in the
original feature units. For an additive model f(x) = b + sum_i f_i(x_i), the interventional
SHAP value of feature i against a background set B is exactly f_i(x_i) - mean_B f_i, which
is what KernelSHAP with the same background estimates.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

Margin = Callable[[np.ndarray], np.ndarray]


def additive_attribution(terms: np.ndarray, background_terms: np.ndarray) -> np.ndarray:
    """f_i(x_i) - mean over the background of f_i, from per-feature terms (n, F) and (B, F)."""
    return terms - background_terms.mean(axis=0)


def kernel_shap(
    f: Margin,
    x: np.ndarray,
    background: np.ndarray,
    nsamples: int | str,
    l1_reg: str | bool,
    seed: int,
) -> np.ndarray:
    """KernelSHAP values (n, F) on the margin scale. KernelExplainer draws its coalitions from
    numpy's global generator, which is reseeded per row so a row's values do not depend on
    which rows were explained before it."""
    import shap

    explainer = shap.KernelExplainer(f, background, link="identity")
    out = np.empty(x.shape, dtype=np.float64)
    for r in range(len(x)):
        np.random.seed((seed * 1_000_003 + r) % 2**32)  # noqa: NPY002, shap uses the global one
        values = explainer.shap_values(x[r : r + 1], nsamples=nsamples, l1_reg=l1_reg, silent=True)
        out[r] = values[0]
    return out


def lime_attributions(
    f: Margin,
    x: np.ndarray,
    train_sample: np.ndarray,
    feature_names: list[str],
    discretize: bool,
    num_samples: int,
    seed: int,
) -> np.ndarray:
    """LIME weights (n, F) for every feature, regression mode on the margin.

    With quartile discretisation (LIME's default) the weight of feature i is that of the
    indicator "x_i is in its own quartile", as LIME reports it. Without it LIME fits on
    standardised features, so the weight is multiplied by the standardised value of x_i to
    be on the margin scale, comparable with SHAP.
    """
    from lime.lime_tabular import LimeTabularExplainer

    explainer = LimeTabularExplainer(
        train_sample,
        mode="regression",
        feature_names=feature_names,
        discretize_continuous=discretize,
        discretizer="quartile",
        random_state=seed,
    )
    n_features = x.shape[1]
    out = np.zeros(x.shape, dtype=np.float64)
    for r in range(len(x)):
        exp = explainer.explain_instance(x[r], f, num_features=n_features, num_samples=num_samples)
        # In regression mode LIME stores the fit under label 1 and its negation under 0.
        for i, w in exp.local_exp[1]:
            out[r, i] = w
    if not discretize:
        scale = np.where(explainer.scaler.scale_ > 0, explainer.scaler.scale_, 1.0)
        out *= (x - explainer.scaler.mean_) / scale
    return out
