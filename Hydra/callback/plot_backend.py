"""Choice of the matplotlib backend for the plotting callbacks."""

import os

import matplotlib


def select_matplotlib_backend() -> str:
    """
    Use QtAgg on a local display and Agg everywhere else; return the backend in use.

    A display forwarded over SSH ("localhost:..." in DISPLAY) gets Agg, since live
    windows would be too slow. A set DISPLAY that cannot be reached (sandbox,
    batch node) or a missing Qt makes QtAgg raise ImportError; Agg is the
    fallback then, so importing the callbacks never fails for lack of a screen.
    """
    display = os.environ.get("DISPLAY", "")
    if display and "localhost" not in display:
        try:
            matplotlib.use("QtAgg")
            return "QtAgg"
        except ImportError:
            pass  # no usable display or Qt: Agg below
    matplotlib.use("Agg")
    return "Agg"
