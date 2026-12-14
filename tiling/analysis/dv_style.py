"""Matplotlib style helper for the tiling analysis (light mode of the dataviz reference palette).

Categorical colours are assigned in FIXED order (never cycled); every series also gets a distinct
marker/linestyle so identity is not colour-alone. Text uses ink tokens, never series colours.
The palette is used as-is from the dataviz skill's references/palette.md (not re-validated here).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
# palette.md slots 1..6: blue, orange, aqua, yellow, magenta, green
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
MARKERS = ["o", "s", "^", "D", "v", "P"]
LINESTYLES = ["-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1))]
SEQ = "Blues"
WARN = "#d03b3b"

# fixed colour per loop order (colour follows the entity, never its rank)
ORDER_STYLE = {k: dict(color=CAT[i], marker=MARKERS[i], ls=LINESTYLES[i])
               for i, k in enumerate(["ijk", "ikj", "jik", "jki", "kij", "kji"])}


def apply():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "text.color": INK, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.edgecolor": AXIS, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 10, "axes.labelsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "legend.frameon": False,
        "lines.linewidth": 1.6, "lines.markersize": 5, "font.size": 9, "figure.dpi": 110,
    })


def stamp(fig, footer_text, banner=None):
    fig.text(0.005, 0.003, footer_text, fontsize=6, color=MUTED, ha="left", va="bottom")
    if banner:
        fig.text(0.5, 0.995, banner, fontsize=9, color=WARN, ha="center", va="top", weight="bold")
