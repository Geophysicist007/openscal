"""Shared plot styling so every notebook and report looks the same."""

import matplotlib as mpl
import matplotlib.pyplot as plt

# categorical slots, always used in this order
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
# single-hue ramp (light -> dark) for 'more time has passed'
BLUE_RAMP = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96", "#0e3d7e"]


def style():
    mpl.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 150,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "lines.linewidth": 2.0,
        "font.size": 10,
    })


def ramp(n):
    """n colours from the blue ramp, light to dark."""
    if n == 1:
        return [BLUE_RAMP[2]]
    idx = [round(i * (len(BLUE_RAMP) - 1) / (n - 1)) for i in range(n)]
    return [BLUE_RAMP[i] for i in idx]


def subplots(*args, **kw):
    kw.setdefault("constrained_layout", True)
    return plt.subplots(*args, **kw)
