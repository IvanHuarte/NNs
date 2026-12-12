"""Decay panels of autoplots/measure_correlations.py: the axis and diagonal series lie over the grey cloud."""

import os
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from autoplots import measure_correlations as M  # noqa: E402
from autoplots import measure_style  # noqa: E402


def test_direction_series_are_drawn_over_the_other_displacements():
    plt = measure_style.pyplot()
    fig, ax = plt.subplots()
    L = 6
    values = 0.25 * np.exp(-np.add.outer(np.arange(L), np.arange(L)) / 3.0)
    M._plot_decay(
        ax, values, 1e-4 * np.ones((L, L)), "C", (("axes", "xy"), ("diagonal", "d"))
    )
    grey = matplotlib.colors.to_rgba(measure_style.GREY)
    drawn = [
        line for line in ax.lines if len(line.get_xdata())
    ]  # skips the legend handles
    is_grey = [matplotlib.colors.to_rgba(line.get_color()) == grey for line in drawn]
    grey_z = [line.get_zorder() for line, g in zip(drawn, is_grey) if g]
    series_z = [line.get_zorder() for line, g in zip(drawn, is_grey) if not g]
    plt.close(fig)
    assert grey_z and series_z
    assert min(series_z) > max(grey_z)
