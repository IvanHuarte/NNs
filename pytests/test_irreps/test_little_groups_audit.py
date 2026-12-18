"""
Independent checks of Hydra/little_groups.py and Hydra/sector_compatibility.py:
G_q as the stabilizer R q = q (mod L) of matrices read off the wrapper's
permutations, the site-origin names measured on exact eigenstates, and the rule
the protocol does not have yet (Real with q != -q).

Run (CPU is enough):
    JAX_PLATFORMS=cpu .venv/bin/python -m pytest pytests/test_irreps/test_little_groups_audit.py -q
"""

import os
import sys

import jax
import netket as nk
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
sys.path.append(ROOT)
sys.path.append(os.path.dirname(__file__))
from test_sector_compatibility import config_nn, stage

from Hydra.exact_diagonalization import irrep_exact_diag
from Hydra.little_groups import little_group
from Hydra.sector_compatibility import check_sector_compatibility

# Linear part in (y, x) of each operation, from the names of the module docstring
# (C4 and C4^3 only as a pair: their direction is a convention).
MATRICES = {
    "E": [[1, 0], [0, 1]],
    "C2": [[-1, 0], [0, -1]],
    "sigma_y": [[-1, 0], [0, 1]],
    "sigma_x": [[1, 0], [0, -1]],
    "sigma_d": [[0, 1], [1, 0]],
    "sigma_d'": [[0, -1], [-1, 0]],
    "C4": [[0, -1], [1, 0]],
    "C4^3": [[0, 1], [-1, 0]],
}


def linear_part(gather, L):
    """Where the content of the sites moves, read off the permutation alone."""
    dest = np.empty(L * L, int)
    dest[gather] = np.arange(L * L)

    def pos(i):
        return np.array(divmod(int(i), L))

    origin = pos(dest[0])
    columns = [(pos(dest[step]) - origin) % L for step in (L, 1)]
    return np.stack([np.where(c > L // 2, c - L, c) for c in columns], axis=1)


@pytest.mark.parametrize("L", [4, 6, 8])
def test_little_group_is_the_stabilizer_of_q(L):
    for q in np.ndindex(L, L):
        lg = little_group((L, L), q)
        stabilizer = {
            name
            for name, R in MATRICES.items()
            if np.all((np.array(R) @ q - q) % L == 0)
        }
        assert set(lg.operation_names) == stabilizer, q
        for op in lg.operations:
            R = linear_part(op.permutation, L)
            pair = {"C4": "C4^3", "C4^3": "C4"}.get(op.name, op.name)
            assert np.array_equal(R, MATRICES[op.name]) or np.array_equal(
                R, MATRICES[pair]
            ), op.name


def heisenberg():
    g = nk.graph.Grid([4, 4], pbc=True, max_neighbor_order=2)
    hi = nk.hilbert.Spin(0.5, N=16, total_sz=0)
    return hi, nk.operator.Heisenberg(hi, g, J=[1.0, 0.5], sign_rule=[False, False])


def site_characters(hi, vector, names):
    """<psi| U_g |psi> with g about site (0, 0)."""
    states = np.asarray(hi.all_states())
    v = vector / np.linalg.norm(vector)
    characters = {}
    for name in names:
        R_inv = np.round(np.linalg.inv(MATRICES[name])).astype(int)
        gather = [((R_inv @ divmod(i, 4)) % 4) @ np.array([4, 1]) for i in range(16)]
        index = np.asarray(hi.states_to_numbers(states[:, gather]))
        moved = np.empty_like(v)
        moved[index] = v
        characters[name] = round(np.vdot(v, moved).real)
    return characters


def name_from(characters, q):
    """C4v and C2v names of the module docstring, from site-origin characters."""
    if "C4" in characters:
        if all(c == 1 for c in characters.values()):
            return "A1"
        if characters["C4"] == 1:
            return "A2"
        return "B1" if characters["sigma_x"] == 1 else "B2"
    along_q = "sigma_y" if q[0] == 0 else "sigma_x"  # the mirror whose line holds q
    if characters["C2"] == 1:
        return "A1" if characters["sigma_x"] == 1 else "A2"
    return "B1" if characters[along_q] == 1 else "B2"


@pytest.mark.parametrize("q", [(2, 2), (2, 0)])
def test_site_names_are_the_characters_about_a_site(q):
    """M: A1 <-> B2, A2 <-> B1; X: A1 <-> B1, A2 <-> B2, measured on the ground
    state of every one-dimensional sector (4x4 J1-J2, z2 = 0)."""
    hi, H = heisenberg()
    lg = little_group((4, 4), q)
    for irrep in (ir for ir in lg.irreps if ir.dimension == 1):
        _, vector = irrep_exact_diag(
            hi,
            H,
            ("Ty", "Tx", "Z2"),
            (*q, 0),
            (4, 4),
            point_projector=lg.projector(irrep.name),
        )
        characters = site_characters(hi, np.asarray(vector).ravel(), lg.operation_names)
        assert name_from(characters, q) == irrep.site_name, irrep.name


def test_real_wrapper_with_a_complex_momentum_is_refused():
    cfg = config_nn(stage((1, 0)), z2=0)
    cfg["symm_wrapper"] = {"Real": {"on": True}, **cfg["symm_wrapper"]}
    assert len(check_sector_compatibility(cfg, (4, 4)).errors) == 1
