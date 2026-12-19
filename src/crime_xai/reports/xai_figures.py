"""Figures for global importance and SHAP, in the style of Khalfa et al. (2025)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from crime_xai.reports.style import INK, LINE, MUTED, RAMP_CMAP, style_axes

METHOD_LABELS = {
    "gain": "Gain (trung bình mỗi lần chia)",
    "permutation": "Permutation (mức giảm ROC-AUC tuần)",
    "mean_abs_shap": "Mean |SHAP| (logit)",
}


def plot_importance(table: pd.DataFrame, top_k: int, title: str, path: Path) -> None:
    """One panel per method in METHOD_LABELS, top_k features each, largest on top."""
    methods = [m for m in METHOD_LABELS if m in table.columns]
    fig, axes = plt.subplots(
        1, len(methods), figsize=(4.2 * len(methods), 0.22 * top_k + 1.2), dpi=150
    )
    for ax, method in zip(np.atleast_1d(axes), methods, strict=True):
        top = table[method].nlargest(top_k)[::-1]
        ax.barh(top.index, top.to_numpy(), color=LINE, height=0.7)
        style_axes(ax, grid_axis="x")
        ax.tick_params(axis="y", labelsize=8, colors=INK)
        ax.set_title(METHOD_LABELS[method], fontsize=9, color=INK, loc="left")
    fig.suptitle(title, fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_shap_summary(
    shap: pd.DataFrame, x: pd.DataFrame, features: list[str], title: str, path: Path, seed: int
) -> None:
    """Strip plot of SHAP values per feature, coloured by the feature's percentile rank."""
    rng = np.random.default_rng(seed)
    fig, ax = plt.subplots(figsize=(7.5, 0.32 * len(features) + 1.4), dpi=150)
    for i, feature in enumerate(reversed(features)):
        rank = x[feature].rank(pct=True).to_numpy()
        jitter = rng.uniform(-0.32, 0.32, len(rank))
        ax.scatter(
            shap[feature],
            i + jitter,
            c=rank,
            cmap=RAMP_CMAP,
            vmin=0,
            vmax=1,
            s=1.5,
            alpha=0.6,
            linewidths=0,
            rasterized=True,
        )
    ax.axvline(0, color=MUTED, linewidth=0.8)
    ax.set_yticks(range(len(features)), list(reversed(features)), fontsize=8, color=INK)
    style_axes(ax, grid_axis="x")
    ax.set_xlabel("SHAP (đóng góp vào logit)", fontsize=9, color=INK)
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    bar = fig.colorbar(plt.cm.ScalarMappable(cmap=RAMP_CMAP), ax=ax, ticks=[0, 1], pad=0.01)
    bar.ax.set_yticklabels(["thấp", "cao"], fontsize=8, color=MUTED)
    bar.set_label("Giá trị biến (phân vị)", fontsize=8, color=MUTED)
    bar.outline.set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_dependence(
    shap: pd.DataFrame, x: pd.DataFrame, features: list[str], title: str, path: Path
) -> None:
    """SHAP value against feature value, one panel per feature; x clipped at its 99.5th
    percentile so a few extreme cells do not flatten the rest."""
    n_cols = 3
    n_rows = -(-len(features) // n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(10, 2.8 * n_rows), dpi=150, squeeze=False)
    for ax, feature in zip(axes.flat, features, strict=False):
        upper = x[feature].quantile(0.995)
        keep = x[feature] <= upper
        ax.scatter(
            x.loc[keep, feature],
            shap.loc[keep, feature],
            color=LINE,
            s=2,
            alpha=0.25,
            linewidths=0,
            rasterized=True,
        )
        ax.axhline(0, color=MUTED, linewidth=0.8)
        style_axes(ax)
        ax.set_title(feature, fontsize=9, color=INK, loc="left")
    for ax in axes.flat[len(features) :]:
        ax.set_axis_off()
    fig.supylabel("SHAP (logit)", fontsize=9, color=INK)
    fig.suptitle(title, fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
