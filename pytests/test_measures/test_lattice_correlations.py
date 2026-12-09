"""Spin and dimer correlations from samples against exact diagonalization (4x4)."""

import jax
import netket as nk
import numpy as np
import pytest

from Hydra.lattice_correlations import (
    COLUMNAR_X_Q,
    NEEL_Q,
    correlation_ratio,
    dimer_correlations,
    order_parameter_squared,
    spin_correlations,
    structure_factor,
)

L = 4
N = L * L
N_SAMPLES = 16384
N_SIGMA = 5  # tolerance in naive standard errors (MC estimates of exact numbers)


def site(x, y):
    return (x % L) * L + y % L


@pytest.fixture(scope="module")
def ground_state():
    """J1-J2 (J2 = 0.5) ground state of the 4x4 torus, row-major sites."""
    hi = nk.hilbert.Spin(0.5, N=N, total_sz=0)
    edges = [(site(x, y), site(x + 1, y), 0) for x in range(L) for y in range(L)]
    edges += [(site(x, y), site(x, y + 1), 0) for x in range(L) for y in range(L)]
    edges += [(site(x, y), site(x + 1, y + 1), 1) for x in range(L) for y in range(L)]
    edges += [(site(x, y), site(x + 1, y - 1), 1) for x in range(L) for y in range(L)]
    graph = nk.graph.Graph(edges=edges)
    H = nk.operator.Heisenberg(hi, graph, J=[1.0, 0.5])
    _, v = nk.exact.lanczos_ed(H, k=1, compute_eigenvectors=True)
    return hi, v[:, 0]


@pytest.fixture(scope="module")
def vstate(ground_state):
    hi, psi = ground_state
    vs = nk.vqs.MCState(
        nk.sampler.ExactSampler(hi),
        nk.models.LogStateVector(hi, param_dtype=complex),
        n_samples=N_SAMPLES,
        seed=0,
        sampler_seed=1,
    )
    vs.parameters = {"logstate": np.log(psi.astype(complex) + 1e-300)}
    return vs


def s_dot_s(hi, i, j):
    sx, sy, sz = (
        nk.operator.spin.sigmax,
        nk.operator.spin.sigmay,
        nk.operator.spin.sigmaz,
    )
    return 0.25 * (
        sx(hi, i) @ sx(hi, j) + sy(hi, i) @ sy(hi, j) + sz(hi, i) @ sz(hi, j)
    )


def expect(op, psi):
    return float(np.real(psi.conj() @ (op.to_sparse() @ psi)))


def exact_spin_correlations(hi, psi):
    C = np.zeros((L, L))
    for dx in range(L):
        for dy in range(L):
            if (dx, dy) == (0, 0):
                C[0, 0] = 0.75
                continue
            C[dx, dy] = np.mean(
                [
                    expect(s_dot_s(hi, site(x, y), site(x + dx, y + dy)), psi)
                    for x in range(L)
                    for y in range(L)
                ]
            )
    return C


def exact_dimer_correlations(hi, psi):
    def bond(x, y):
        return s_dot_s(hi, site(x, y), site(x + 1, y))

    mean_bond = expect(bond(0, 0), psi)
    D = np.zeros((L, L))
    for dx in range(L):
        for dy in range(L):
            values = []
            for x in range(L):
                for y in range(L):
                    a, b = bond(x, y), bond(x + dx, y + dy)
                    values.append(expect(a @ b, psi) / 2 + expect(b @ a, psi) / 2)
            D[dx, dy] = np.mean(values) - mean_bond**2
    return D, mean_bond


def test_spin_correlations_match_exact(ground_state, vstate):
    exact = exact_spin_correlations(*ground_state)
    C = spin_correlations(vstate, jax.random.key(0), chunk_size=4096)
    assert np.all(np.abs(C.mean - exact) < N_SIGMA * C.error + 1e-12)
    assert np.isclose(exact.sum(), 0.0, atol=1e-10)  # S_total = 0


def test_structure_factor_and_ratio_from_exact(ground_state):
    exact = exact_spin_correlations(*ground_state)
    s_q = structure_factor(exact)
    assert np.isclose(s_q[0, 0], 0.0, atol=1e-10)  # singlet
    assert order_parameter_squared(s_q, NEEL_Q) == pytest.approx(s_q[2, 2] / N)
    assert 0 < correlation_ratio(s_q, NEEL_Q) < 1  # (pi, pi) peak


def test_dimer_correlations_match_exact(ground_state, vstate):
    exact, exact_bond = exact_dimer_correlations(*ground_state)
    (D, bond) = dimer_correlations(vstate, jax.random.key(1), chunk_size=4096)
    # the bond estimator P/2 - 1/4 lies in [-3/4, 1/4]: std <= 1/2 per sample
    assert bond == pytest.approx(exact_bond, abs=N_SIGMA * 0.5 / np.sqrt(N_SAMPLES))
    assert np.all(np.abs(D.mean - exact) < N_SIGMA * D.error + 1e-12)
    s_q = structure_factor(exact)
    assert np.isfinite(correlation_ratio(s_q, COLUMNAR_X_Q))
