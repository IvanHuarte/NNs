"""Magnetizations from samples and the Neel sign."""

import netket as nk
import numpy as np

from Hydra.observables import _magnetizations_vs, neel_sign


def test_neel_sign_square():
    g = nk.graph.Square(4)
    eps = neel_sign(g.n_nodes)
    assert all(eps[i] != eps[j] for i, j in g.edges())


def test_magnetizations_from_samples_heisenberg_4x4():
    g = nk.graph.Square(4)
    hi = nk.hilbert.Spin(0.5, N=g.n_nodes, total_sz=0)
    _, v = nk.exact.lanczos_ed(
        nk.operator.Heisenberg(hi, g), k=1, compute_eigenvectors=True
    )
    psi = v[:, 0]
    p = np.abs(psi) ** 2
    s = np.asarray(hi.all_states())
    exact = (p * (s @ neel_sign(g.n_nodes) / g.n_nodes) ** 2).sum()
    vs = nk.vqs.MCState(
        nk.sampler.ExactSampler(hi),
        nk.models.LogStateVector(hi, param_dtype=complex),
        n_samples=20000,
        seed=0,
        sampler_seed=1,
    )
    vs.parameters = {"logstate": np.log(psi.astype(complex) + 1e-300)}
    m, _, m2, ms2 = _magnetizations_vs(vs)
    assert abs(float(m)) < 1e-12 and abs(float(m2)) < 1e-12  # total_sz = 0
    assert abs(float(ms2) - exact) < 0.01
