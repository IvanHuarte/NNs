"""
Diagnostics of a variational state that do not involve the Hamiltonian:
the phases of its amplitudes on the samples and the spectrum of its quantum
geometric tensor (QGT, the S matrix of stochastic reconfiguration).

Sites are row-major on an L x L torus (site i = x * L + y); samples hold
sigma = +-1.
"""

import jax
import jax.numpy as jnp
import netket as nk
import numpy as np

from .lattice_correlations import flat_samples, lattice_side, log_values

# Sign rules (-1)^(up spins on sublattice A) of collinear orders, keyed by the
# ordering vector Q in units of pi; A = sites with Q . r / pi even.
SIGN_RULES = {
    "Marshall (Neel)": (1, 1),
    "stripe (pi,0)": (1, 0),
    "stripe (0,pi)": (0, 1),
}


def sample_phases(vstate, *, chunk_size=1024):
    """(sigma, phases): the samples (n_samples, N), sigma = +-1, and the phases
    arg psi(sigma) of their amplitudes."""
    sigma = flat_samples(vstate)
    phase = np.asarray(jnp.imag(log_values(vstate, sigma, chunk_size)))
    return np.asarray(sigma), phase


def up_count_on_sublattice(sigma, q_units_of_pi):
    """Number of up spins on sublattice A (Q . r / pi even), per sample."""
    L = lattice_side(sigma.shape[1])
    i = np.arange(L * L)
    qx, qy = q_units_of_pi
    on_a = (qx * (i // L) + qy * (i % L)) % 2 == 0
    return (sigma[:, on_a] > 0).sum(axis=1)


def sign_rule_agreement(sigma, phase, q_units_of_pi):
    """|<exp(i (phase - pi N_up^A))>| over the samples: 1 when every amplitude
    follows the sign rule of ordering vector Q (up to a global phase), about 0
    for unrelated or complex phases."""
    relative = phase - np.pi * up_count_on_sublattice(sigma, q_units_of_pi)
    return float(np.abs(np.mean(np.exp(1j * relative))))


def reality(phase):
    """|<exp(2 i phase)>|: 1 for a real state (phases 0 or pi up to a global
    phase), about 0 when the phases cover the circle (e.g. momentum k with
    2k != 0)."""
    return float(np.abs(np.mean(np.exp(2j * phase))))


def centered_phases(phase):
    """Phases shifted by their circular mean and wrapped to (-pi, pi]."""
    mean = np.angle(np.mean(np.exp(1j * phase)))
    return np.angle(np.exp(1j * (phase - mean)))


def qgt_spectrum(vstate, *, chunk_size=None):
    """
    Eigenvalues (descending, >= 0) of the QGT S = O^H O of the samples, with
    O the centered log-derivatives over sqrt(n_samples), as NetKet builds it
    for SR. Only the n_samples (or 2 n_samples in complex mode) largest can be
    nonzero; they are the eigenvalues of O O^H, which is cheaper to diagonalize
    when there are more parameters than samples. Real parameters only (the
    networks here); holomorphic (complex-parameter) states are not supported.

    The Jacobian is built chunk_size samples at a time on the device and kept
    in host memory (8 x rows x parameters bytes), so only one chunk has to fit
    on the GPU.
    """
    if any(jnp.iscomplexobj(p) for p in jax.tree_util.tree_leaves(vstate.parameters)):
        raise NotImplementedError("qgt_spectrum needs real parameters")
    rows = _centered_jacobian_rows(vstate, chunk_size)
    n_rows, n_parameters = rows.shape
    small = rows @ rows.T if n_rows <= n_parameters else rows.T @ rows
    del rows
    eigenvalues = np.linalg.eigvalsh(small / vstate.n_samples)[::-1]
    return np.clip(eigenvalues, 0.0, None)


def _centered_jacobian_rows(vstate, chunk_size):
    """Log-derivatives of the samples minus their mean, as a host float64
    array of one row per sample (two, Re and Im, in complex mode)."""
    samples = vstate.samples.reshape(-1, vstate.samples.shape[-1])
    n_samples = samples.shape[0]
    chunk_size = chunk_size or n_samples
    mode = nk.jax.jacobian_default_mode(
        vstate._apply_fun, vstate.parameters, vstate.model_state, samples[:1]
    )
    jacobian = None
    for start in range(0, n_samples, chunk_size):
        chunk = nk.jax.jacobian(
            vstate._apply_fun,
            vstate.parameters,
            samples[start : start + chunk_size],
            vstate.model_state,
            mode=mode,
            dense=True,
        )
        chunk = np.asarray(chunk, dtype=np.float64)
        if jacobian is None:
            jacobian = np.empty((n_samples, *chunk.shape[1:]))
        jacobian[start : start + chunk.shape[0]] = chunk
    jacobian -= jacobian.mean(axis=0)
    return jacobian.reshape(-1, jacobian.shape[-1])


def effective_rank(eigenvalues, relative_threshold):
    """Number of eigenvalues above relative_threshold * the largest."""
    return int(np.sum(eigenvalues > relative_threshold * eigenvalues[0]))


def participation_ratio(eigenvalues):
    """(sum lambda)^2 / sum lambda^2: how many directions carry the curvature."""
    return float(eigenvalues.sum() ** 2 / np.sum(eigenvalues**2))
