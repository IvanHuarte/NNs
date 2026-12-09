"""Phases and QGT spectrum of small exact states."""

import netket as nk
import numpy as np
import pytest

from Hydra.wavefunction_diagnostics import (
    effective_rank,
    marshall_sign_agreement,
    participation_ratio,
    qgt_spectrum,
    sample_phases,
)

L = 4


def exact_state(J2, n_samples=4096):
    graph = nk.graph.Square(L, max_neighbor_order=2)
    hi = nk.hilbert.Spin(0.5, N=graph.n_nodes, total_sz=0)
    H = nk.operator.Heisenberg(hi, graph, J=[1.0, J2])
    _, v = nk.exact.lanczos_ed(H, k=1, compute_eigenvectors=True)
    vs = nk.vqs.MCState(
        nk.sampler.ExactSampler(hi),
        nk.models.LogStateVector(hi, param_dtype=complex),
        n_samples=n_samples,
        seed=0,
        sampler_seed=1,
    )
    vs.parameters = {"logstate": np.log(v[:, 0].astype(complex) + 1e-300)}
    return vs


def test_heisenberg_has_the_marshall_sign():
    # Marshall's theorem: for J2 = 0 every amplitude has sign (-1)^(N_up on A)
    _, relative = sample_phases(exact_state(J2=0.0))
    assert marshall_sign_agreement(relative) == pytest.approx(1.0, abs=1e-8)


def test_frustration_breaks_the_marshall_sign():
    phases, relative = sample_phases(exact_state(J2=0.5))
    assert np.allclose(np.abs(np.sin(phases)), 0, atol=1e-6)  # real state
    assert marshall_sign_agreement(relative) < 1 - 1e-3


def test_qgt_spectrum_matches_dense_qgt():
    vs = nk.vqs.MCState(
        nk.sampler.ExactSampler(nk.hilbert.Spin(0.5, 8)),
        # real parameters, complex amplitudes: the networks' (complex) mode
        nk.models.RBMModPhase(alpha=1, param_dtype=float),
        n_samples=32,  # 2 x 32 real rows, fewer than the 160 parameters
        seed=0,
    )
    eig = qgt_spectrum(vs)
    dense = np.linalg.eigvalsh(
        np.asarray(nk.optimizer.qgt.QGTJacobianDense(vs).to_dense())
    )
    reference = np.clip(dense[::-1][: eig.size], 0, None)
    assert np.allclose(eig, reference, atol=1e-10)
    assert effective_rank(eig, 1e-10) <= 64
    assert 1 <= participation_ratio(eig) <= effective_rank(eig, 1e-10)
