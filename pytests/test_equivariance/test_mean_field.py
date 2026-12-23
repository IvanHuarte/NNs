"""
Pairing functions of projected BCS states (Hydra/NN/NN/SingleModules/mean_field.py)
against the exact ground state of the BCS Hamiltonian in Fock space, and the
boundary conditions of the Z2 Dirac spin liquid.

Run (CPU is enough):
    JAX_PLATFORMS=cpu .venv/bin/python -m pytest pytests/test_equivariance/test_mean_field.py -q
"""

import itertools
import os
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla

jax.config.update("jax_enable_x64", True)

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))
from Hydra.NN.NN.SingleModules.BackflowPairingHead import log_projected_amplitude
from Hydra.NN.NN.SingleModules.mean_field import (
    MeanFieldError,
    dsl_boundary,
    dsl_pairing_function,
    pairing_function,
)

# ---------------------------------------------------------------------------
# Exact reference: the BCS Hamiltonian in Fock space (modes 2i + s, s = 0 up)
# ---------------------------------------------------------------------------


def annihilators(n_modes):
    """c_p as sparse matrices; basis |n> = prod_{p ascending} (c^dag_p)^{n_p} |0>."""
    states = np.arange(2**n_modes)
    ops = []
    for p in range(n_modes):
        occupied = (states >> p) & 1 == 1
        below = np.array([bin(s & ((1 << p) - 1)).count("1") for s in states])
        rows, cols = states[occupied] ^ (1 << p), states[occupied]
        ops.append(
            sp.csr_matrix(
                ((-1.0) ** below[occupied], (rows, cols)), shape=(2**n_modes,) * 2
            )
        )
    return ops


def shifted_matrix(lattice_size, bonds, antiperiodic):
    """sum_i sum_d value (|i><i+d| + h.c.), written with coordinate arrays."""
    L0, L1 = lattice_size
    y, x = np.divmod(np.arange(L0 * L1), L1)
    matrix = np.zeros((L0 * L1,) * 2)
    for (dy, dx), value in bonds.items():
        yy, xx = y + dy, x + dx
        sign = np.ones(L0 * L1)
        if antiperiodic[0]:
            sign *= (-1.0) ** np.floor_divide(yy, L0)
        if antiperiodic[1]:
            sign *= (-1.0) ** np.floor_divide(xx, L1)
        j = (yy % L0) * L1 + xx % L1
        np.add.at(matrix, (np.arange(L0 * L1), j), sign * value)
        np.add.at(matrix, (j, np.arange(L0 * L1)), sign * value)
    return matrix


def exact_projected_amplitudes(lattice_size, hopping, pairing, antiperiodic):
    """Ground state of H in Fock space, read on the Sz = 0 one-per-site states
    f^dag_{1 s_1} ... f^dag_{N s_N}|0>: {spins tuple: amplitude}."""
    n_sites = lattice_size[0] * lattice_size[1]
    T = shifted_matrix(lattice_size, hopping, antiperiodic)
    D = shifted_matrix(lattice_size, pairing, antiperiodic)
    c = annihilators(2 * n_sites)
    up, dn = c[0::2], c[1::2]
    H = sum(
        T[i, j] * (up[i].T @ up[j] + dn[i].T @ dn[j])
        for i in range(n_sites)
        for j in range(n_sites)
        if T[i, j]
    )
    pair = sum(
        D[i, j] * (up[i].T @ dn[j].T)
        for i in range(n_sites)
        for j in range(n_sites)
        if D[i, j]
    )
    H = H + pair + pair.T
    energies, vectors = spla.eigsh(H, k=2, which="SA")
    assert energies[1] - energies[0] > 1e-6, "degenerate mean-field ground state"
    ground = vectors[:, np.argmin(energies)]
    out = {}
    for ups in itertools.combinations(range(n_sites), n_sites // 2):
        spins = tuple(1 if i in ups else -1 for i in range(n_sites))
        index = sum(1 << (2 * i + (0 if s > 0 else 1)) for i, s in enumerate(spins))
        out[spins] = ground[index]
    return out


CASES = [  # 2 x 4 torus, generic couplings, the three kinds of boundary conditions
    (
        {(0, 1): 1.0, (1, 0): 0.7},
        {(0, 1): 0.5, (1, 0): -0.4, (1, 1): 0.3},
        (False, True),
    ),
    (
        {(0, 1): 1.0, (1, 0): 0.6},
        {(0, 1): 0.45, (1, 0): -0.5, (1, -1): 0.2},
        (True, False),
    ),
    (
        {(0, 1): 1.0, (1, 0): 0.8},
        {(0, 1): 0.3, (1, 0): -0.35, (1, 1): 0.25},
        (True, True),
    ),
]


@pytest.mark.parametrize("hopping, pairing, antiperiodic", CASES)
def test_projected_pairing_state_is_the_projected_bcs_ground_state(
    hopping, pairing, antiperiodic
):
    lattice_size = (2, 4)
    exact = exact_projected_amplitudes(lattice_size, hopping, pairing, antiperiodic)
    g = pairing_function(lattice_size, hopping, pairing, antiperiodic)
    spins = np.array(list(exact))
    phi = jnp.broadcast_to(jnp.asarray(g), (len(spins), *g.shape))

    log_psi = np.asarray(log_projected_amplitude(phi, jnp.asarray(spins))).ravel()

    psi, reference = np.exp(log_psi).real, np.array(list(exact.values()))
    scale = psi @ reference / (psi @ psi)  # the global constant of the projection
    np.testing.assert_allclose(
        scale * psi, reference, atol=1e-10 * np.abs(reference).max()
    )
    assert np.abs(reference).max() > 1e-3  # a nonzero projected state


def test_pairing_function_is_symmetric_and_normalized():
    g = dsl_pairing_function((6, 6), eta_d=1.0, eta_xy=0.2)

    np.testing.assert_allclose(g, g.T, atol=1e-12)
    assert np.isclose(np.abs(g).max(), 1.0)


@pytest.mark.parametrize("L", [4, 6, 8])
def test_projected_dsl_has_zero_momentum(L):
    g = dsl_pairing_function((L, L), eta_d=1.0, eta_xy=0.3)
    rng = np.random.default_rng(L)
    spins = np.array([rng.permutation([1.0, -1.0] * (L * L // 2)) for _ in range(4)])
    grid = spins.reshape(-1, L, L)
    phi = jnp.broadcast_to(jnp.asarray(g), (4, L * L, L * L))

    base = log_projected_amplitude(phi, jnp.asarray(spins))
    for shift in [(1, 0), (0, 1), (2, 3)]:
        moved = np.roll(grid, shift, axis=(1, 2)).reshape(4, -1)
        log_moved = log_projected_amplitude(phi, jnp.asarray(moved))
        np.testing.assert_allclose(np.exp(log_moved - base), 1.0, atol=1e-9)


@pytest.mark.parametrize(
    "L, antiperiodic",
    [(4, (False, False)), (6, (True, True))],  # Dirac points on the k grid
)
def test_boundary_conditions_with_zero_modes_are_refused(L, antiperiodic):
    hopping = {(0, 1): 1.0, (1, 0): 1.0}
    pairing = {(0, 1): 1.0, (1, 0): -1.0, (2, 2): 0.3, (2, -2): -0.3}
    with pytest.raises(MeanFieldError, match="zero modes"):
        pairing_function((L, L), hopping, pairing, antiperiodic)


def test_dsl_boundary_conditions():
    assert dsl_boundary((4, 4)) == (True, True)
    assert dsl_boundary((8, 8)) == (True, True)
    assert dsl_boundary((6, 6)) == (True, False)
    assert dsl_boundary((10, 10)) == (True, False)
    with pytest.raises(MeanFieldError, match="L even"):
        dsl_boundary((4, 6))
