"""plot_modphase: the figure with and without the exact (ED) state."""

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

from Hydra.dynamic_plots import plot_modphase  # noqa: E402
from Hydra.observables import modphase  # noqa: E402


def random_state(seed):
    rng = np.random.default_rng(seed)
    psi = rng.standard_normal(64) + 1j * rng.standard_normal(64)
    return psi / np.linalg.norm(psi)


@pytest.mark.parametrize("with_ED", [True, False])
def test_plot_modphase_draws(with_ED):
    modphase_vs = modphase(random_state(0))
    modphase_ED = modphase(random_state(1)) if with_ED else None

    fig, ax = plot_modphase(None, modphase_vs, step=3, modphase_ED=modphase_ED)

    assert len(ax) == (4 if with_ED else 3)
    phase_text = "".join(t.get_text() for t in ax[-1].texts)
    assert r"\varphi_{vs}" in phase_text
    assert (r"\varphi_{ED}" in phase_text) == with_ED
    plt.close(fig)
