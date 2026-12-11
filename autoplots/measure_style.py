"""Shared look of the per-state measurement figures (measure_*.py, plot_*.py)."""

from pathlib import Path

STYLE_FILE = Path(__file__).with_name("measures.mplstyle")
# Okabe-Ito, the colors of the paper figures (colour-blind safe)
BLUE, ORANGE, GREEN, PINK, GREY = "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#7F7F7F"
DIVERGING = "RdBu_r"  # negative blue, zero white, positive red
TEXT_BOX = {"boxstyle": "round,pad=0.3", "fc": "white", "ec": "0.7", "lw": 0.5}


def pyplot():
    """matplotlib.pyplot with the Agg backend and the measurement style."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.style.use(STYLE_FILE)
    return plt


def symmetric_limits(*arrays):
    """(-m, m) with m the largest |value|: zero sits at the white of DIVERGING."""
    import numpy as np

    limit = max(float(np.max(np.abs(a))) for a in arrays)
    return -limit, limit


def save(fig, out, name):
    """<out>/<name>.png and .pdf; prints the png path."""
    import os

    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"))
    print(f"plot: {os.path.join(out, name + '.png')}")
