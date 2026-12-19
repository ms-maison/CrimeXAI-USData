"""Colours and axes style shared by the report figures."""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

INK = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"
LINE = "#257de0"
EMPTY = "#efefef"
# Sequential blue, light to dark.
RAMP = ["#b6d5f8", "#6aabf1", "#257de0", "#1757ac", "#0e3d7e"]
RAMP_CMAP = LinearSegmentedColormap.from_list("ramp", RAMP)


def style_axes(ax: plt.Axes, grid_axis: str = "y") -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
