"""
Sectors (q, z2, rho) of J1-J2 on the 4x4 lattice at J2/J1 = 0.5 (CouplingModel,
Pauli units), by exact diagonalization with the point-group projectors of the
catalog (irrep_exact_diag with point_projector, sector_dimension), and the
exact symmetry check of H.

Run (CPU is enough):
    JAX_PLATFORMS=cpu .venv/bin/python -m pytest pytests/test_irreps -q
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
import irrep_catalog as catalog_script
from Hydra.exact_diagonalization import (
    calc_exact_diag,
    commuting_operations,
    irrep_exact_diag,
)
from Hydra.little_groups import (
    irrep_catalog,
    little_group,
    translation_permutation,
    wrapper_point_operations,
)
from Hydra.NN.NN.Symm.C4v import c4v_characters

SIZE = (4, 4)
CONFIG1 = {
    "mode": "for",
    "sizes": [list(SIZE)],
    "kwargs_lattice": {"bc": "periodic", "order": "default_2"},
    "S_operators": False,
    "CM": {
        "selection": "J1J2Square",
        "J1J2Square": {"J1": 1.0, "J2_list": [0.5], "fields": [0.0, 0.0, 0.0]},
    },
}
# 4x4 ground state at J2 = 0.5 in Pauli units (docs/07: E/N = -0.5286 in S units)
E_GROUND = -33.831693
# Lanczos converges each energy to tol = 1e-10 (relative); 1e-8 absolute on
# energies of order 30 is above that and far below any level spacing here.
ENERGY_TOLERANCE = 1e-8


@pytest.fixture(scope="module")
def j1j2():
    hilbert, hamiltonian, *_ = catalog_script.build_hamiltonian(CONFIG1, SIZE, 0)
    catalog = irrep_catalog(SIZE)
    plain, projected = catalog_script.sector_energies(hilbert, hamiltonian, catalog)
    return hilbert, hamiltonian, catalog, plain, projected


def test_subsector_dimensions_add_up_to_the_sector(j1j2):
    """sum_rho d_rho dim(q, z2, rho, row 0) = dim(q, z2), at every (q, z2)."""
    _, _, catalog, plain, projected = j1j2
    for lg in catalog.little_groups:
        for z2 in catalog.parities:
            total = sum(
                irrep.dimension * projected[(lg.momentum, z2, irrep.name)][0]
                for irrep in lg.irreps
            )
            assert total == plain[(lg.momentum, z2)][0], (lg.momentum, z2)


def test_lowest_subsector_energy_is_the_sector_energy(j1j2):
    """min_rho E(q, z2, rho) = E(q, z2) of irrep_exact_diag without point group."""
    _, _, catalog, plain, projected = j1j2
    for lg in catalog.little_groups:
        for z2 in catalog.parities:
            lowest = min(
                projected[(lg.momentum, z2, irrep.name)][1]
                for irrep in lg.irreps
                if projected[(lg.momentum, z2, irrep.name)][1] is not None
            )
            assert lowest == pytest.approx(
                plain[(lg.momentum, z2)][1], abs=ENERGY_TOLERANCE
            )


def test_ground_state_is_gamma_even_a1(j1j2):
    _, _, _, _, projected = j1j2
    energies = {key: e for key, (_, e) in projected.items() if e is not None}
    lowest = min(energies, key=energies.get)
    assert lowest == ((0, 0), 0, "A1")
    assert energies[lowest] == pytest.approx(E_GROUND, abs=1e-6)


def symmetry_permutations(size):
    return {
        "Ty": translation_permutation(size, (1, 0)),
        "Tx": translation_permutation(size, (0, 1)),
        **{op.name: op.permutation for op in wrapper_point_operations(size)},
    }


def test_j1j2_commutes_with_every_operation(j1j2):
    hilbert, hamiltonian, *_ = j1j2
    commuting = commuting_operations(hilbert, hamiltonian, symmetry_permutations(SIZE))
    assert all(commuting.values()) and len(commuting) == 11


def test_anisotropic_couplings_break_the_rotations():
    """Control: J_y != J_x keeps translations, C2, the axial mirrors and the flip."""
    L = 4
    hilbert = nk.hilbert.Spin(s=1 / 2, N=L * L, total_sz=0)
    z = nk.operator.spin.sigmaz
    hamiltonian = sum(
        J * z(hilbert, y * L + x) @ z(hilbert, ((y + dy) % L) * L + (x + dx) % L)
        for y in range(L)
        for x in range(L)
        for (dy, dx), J in (((0, 1), 1.0), ((1, 0), 0.7))
    )
    commuting = commuting_operations(hilbert, hamiltonian, symmetry_permutations(SIZE))
    assert [name for name, ok in commuting.items() if not ok] == [
        "C4",
        "C4^3",
        "sigma_d",
        "sigma_d'",
    ]


def amplitudes_at(hilbert, vector, site_permutation):
    """psi(g s) for every basis state s, (g s) = s[site_permutation]."""
    states = np.asarray(hilbert.all_states())
    return vector[np.asarray(hilbert.states_to_numbers(states[:, site_permutation]))]


@pytest.mark.parametrize(
    "q, z2, name",
    [((2, 2), 1, "B2"), ((2, 2), 0, "A1"), ((2, 0), 0, "A1"), ((2, 1), 1, "A''")],
)
def test_sector_states_transform_as_the_wrapper_says(j1j2, q, z2, name):
    """The ED state of (q, z2, rho): psi(T_t s) = exp(2 pi i q.t / L) psi(s),
    psi(g s) = chi_rho(g) psi(s) with the wrapper's operations (the C4v
    wrapper's own characters at M), and chi of site_name with the same
    operations about site (0, 0)."""
    hilbert, hamiltonian, *_ = j1j2
    lg = little_group(SIZE, q)
    irrep = lg.irrep(name)
    _, x = irrep_exact_diag(
        hilbert,
        hamiltonian,
        ("Tx", "Ty", "Z2"),
        q + (z2,),
        SIZE,
        point_projector=lg.projector(name),
    )
    for shift in ((1, 0), (0, 1)):
        phase = np.exp(2j * np.pi * np.dot(q, shift) / SIZE[0])
        T = translation_permutation(SIZE, shift)
        np.testing.assert_allclose(amplitudes_at(hilbert, x, T), phase * x, atol=1e-8)
    if len(lg.operations) == 8:
        np.testing.assert_allclose(irrep.characters, c4v_characters(name), atol=1e-12)
    site = little_group(SIZE, q).irrep(irrep.site_name)  # characters of the site name
    for op, chi, chi_site in zip(
        lg.operations, irrep.characters, site.characters, strict=True
    ):
        np.testing.assert_allclose(
            amplitudes_at(hilbert, x, op.permutation), chi * x, atol=1e-8
        )
        L = SIZE[0]
        sites = np.stack(np.unravel_index(np.arange(L * L), SIZE), axis=-1)
        destination = np.ravel_multi_index(((sites @ op.matrix.T) % L).T, SIZE)
        np.testing.assert_allclose(
            amplitudes_at(hilbert, x, np.argsort(destination)), chi_site * x, atol=1e-8
        )


@pytest.mark.parametrize("name", ["A1", "B1", "B2"])
def test_ed_reference_of_a_c4v_run_is_its_point_sector(j1j2, name):
    """A run with the C4v wrapper at Gamma, z2 even: E_irrep of (q, z2, rho)."""
    from test_sector_compatibility import config_nn, stage

    hilbert, hamiltonian, _, _, projected = j1j2
    cfg = config_nn(stage((0, 0)), c4v=name, z2=0)
    ed = calc_exact_diag(hilbert, hamiltonian, cfg, SIZE)
    assert (ed.symmetries, ed.irrep) == (("Tx", "Ty", "Z2", "C4v"), (0, 0, 0, name))
    assert ed.E_irrep == pytest.approx(
        projected[((0, 0), 0, name)][1], abs=ENERGY_TOLERANCE
    )
    if name == "A1":
        assert ed.E_irrep == pytest.approx(E_GROUND, abs=1e-6)
