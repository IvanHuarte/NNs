"""Phases and QGT spectrum of small exact states."""

import netket as nk
import numpy as np
import pytest

from Hydra.wavefunction_diagnostics import (
    SIGN_RULES,
    effective_rank,
    participation_ratio,
    qgt_spectrum,
    reality,
    sample_phases,
    sign_rule_agreement,
)

L = 4


MARSHALL = SIGN_RULES["Marshall (Neel)"]


def exact_state(J2, *, J1=1.0, n_samples=4096, extra_phase=None):
    graph = nk.graph.Square(L, max_neighbor_order=2)
    hi = nk.hilbert.Spin(0.5, N=graph.n_nodes, total_sz=0)
    H = nk.operator.Heisenberg(hi, graph, J=[J1, J2])
    _, v = nk.exact.lanczos_ed(H, k=1, compute_eigenvectors=True)
    amplitudes = v[:, 0].astype(complex)
    if extra_phase is not None:
        amplitudes = amplitudes * np.exp(1j * extra_phase(amplitudes.size))
    vs = nk.vqs.MCState(
        nk.sampler.ExactSampler(hi),
        nk.models.LogStateVector(hi, param_dtype=complex),
        n_samples=n_samples,
        seed=0,
        sampler_seed=1,
    )
    vs.parameters = {"logstate": np.log(amplitudes + 1e-300)}
    return vs


def test_heisenberg_has_the_marshall_sign():
    # Marshall's theorem: for J2 = 0 every amplitude has sign (-1)^(N_up on A)
    sigma, phase = sample_phases(exact_state(J2=0.0))
    assert sign_rule_agreement(sigma, phase, MARSHALL) == pytest.approx(1, abs=1e-8)


def test_frustration_breaks_the_marshall_sign():
    sigma, phase = sample_phases(exact_state(J2=0.5))
    assert reality(phase) == pytest.approx(1, abs=1e-8)
    assert sign_rule_agreement(sigma, phase, MARSHALL) < 1 - 1e-3


@pytest.mark.parametrize("rule", ["stripe (pi,0)", "stripe (0,pi)"])
def test_decoupled_diagonals_have_the_stripe_sign(rule):
    # J1 = 0: the J2 bonds (+-1, +-1) join sites of opposite x (and y) parity,
    # so the lattice is bipartite for both stripe sublattices and Marshall's
    # theorem gives their sign rules; the Neel rule then fails.
    sigma, phase = sample_phases(exact_state(J2=1.0, J1=0.0))
    assert sign_rule_agreement(sigma, phase, SIGN_RULES[rule]) == pytest.approx(
        1, abs=1e-8
    )
    assert sign_rule_agreement(sigma, phase, MARSHALL) < 0.5


def test_random_phases_are_not_real():
    rng = np.random.default_rng(0)
    state = exact_state(J2=0.5, extra_phase=lambda n: rng.uniform(0, 2 * np.pi, n))
    sigma, phase = sample_phases(state)
    # |mean of 4096 unit phasors| ~ 1/sqrt(4096) = 0.016; 0.1 is > 6 sigma
    assert reality(phase) < 0.1
    assert sign_rule_agreement(sigma, phase, MARSHALL) < 0.1


@pytest.mark.parametrize("chunk_size", [None, 12])  # 12: uneven last chunk
def test_qgt_spectrum_matches_dense_qgt(chunk_size):
    vs = nk.vqs.MCState(
        nk.sampler.ExactSampler(nk.hilbert.Spin(0.5, 8)),
        # real parameters, complex amplitudes: the networks' (complex) mode
        nk.models.RBMModPhase(alpha=1, param_dtype=float),
        n_samples=32,  # 2 x 32 real rows, fewer than the 160 parameters
        seed=0,
    )
    eig = qgt_spectrum(vs, chunk_size=chunk_size)
    dense = np.linalg.eigvalsh(
        np.asarray(nk.optimizer.qgt.QGTJacobianDense(vs).to_dense())
    )
    reference = np.clip(dense[::-1][: eig.size], 0, None)
    assert np.allclose(eig, reference, atol=1e-10)
    assert effective_rank(eig, 1e-10) <= 64
    assert 1 <= participation_ratio(eig) <= effective_rank(eig, 1e-10)
