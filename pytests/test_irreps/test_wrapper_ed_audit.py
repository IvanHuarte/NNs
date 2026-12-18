"""
irrep_exact_diag with the C4v wrapper ("C4v" in the symmetries): the wrapper's
projection only commutes with the momentum projection when every operation is
in the little group of q. Outside it the product of the two is no projector and
the Lanczos result means nothing.

Run (CPU is enough):
    JAX_PLATFORMS=cpu .venv/bin/python -m pytest pytests/test_irreps/test_wrapper_ed_audit.py -q
"""

import os
import sys

import jax
import netket as nk
import pytest

jax.config.update("jax_enable_x64", True)

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))
from Hydra.exact_diagonalization import irrep_exact_diag

SYMMETRIES = ("Ty", "Tx", "Z2", "C4v")


def heisenberg():
    g = nk.graph.Grid([4, 4], pbc=True, max_neighbor_order=2)
    hi = nk.hilbert.Spin(0.5, N=16, total_sz=0)
    return hi, nk.operator.Heisenberg(hi, g, J=[1.0, 0.5], sign_rule=[False, False])


@pytest.mark.parametrize(
    "irrep, energy",
    [((0, 0, 0, "A1"), -33.831693405579), ((2, 2, 1, "B2"), -30.371072853485)],
)
def test_wrapper_sector_where_c4v_keeps_q(irrep, energy):
    """Gamma A1 is the ground state; M with Z2 odd has its minimum in B2 (wrapper
    names; the minimum over the little-group irreps of (2, 2, z2 = 1))."""
    hi, H = heisenberg()
    assert irrep_exact_diag(hi, H, SYMMETRIES, irrep, (4, 4))[0] == pytest.approx(
        energy, abs=1e-9
    )


@pytest.mark.parametrize("q", [(2, 0), (1, 0)])
def test_wrapper_outside_the_little_group_raises(q):
    hi, H = heisenberg()
    with pytest.raises(ValueError):
        irrep_exact_diag(hi, H, SYMMETRIES, (*q, 0, "A1"), (4, 4))
