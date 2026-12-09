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


def sample_phases(vstate, *, chunk_size=1024):
    """
    Phases arg psi(sigma) of the samples, wrapped to (-pi, pi], and the same
    phases relative to the Marshall sign (-1)^(number of up spins on the
    sublattice x + y even). Both are shifted by the circular mean so that a
    global phase does not matter. Returns (phases, marshall_relative).
    """
    sigma = flat_samples(vstate)
    phase = np.asarray(jnp.imag(log_values(vstate, sigma, chunk_size)))
    relative = phase - np.pi * marshall_up_count(np.asarray(sigma))
    return _centered(phase), _centered(relative)


def marshall_up_count(sigma):
    """Number of up spins on sublattice A (x + y even), per sample."""
    L = lattice_side(sigma.shape[1])
    i = np.arange(L * L)
    on_a = (i // L + i % L) % 2 == 0
    return (sigma[:, on_a] > 0).sum(axis=1)


def marshall_sign_agreement(marshall_relative):
    """<cos(phase - Marshall phase)>: 1 for a state with the Marshall sign
    structure, about 0 for unrelated signs."""
    return float(np.mean(np.cos(marshall_relative)))


def qgt_spectrum(vstate, *, chunk_size=None):
    """
    Eigenvalues (descending, >= 0) of the QGT S = O^H O of the samples, with
    O the centered log-derivatives over sqrt(n_samples), as NetKet builds it
    for SR. Only the n_samples (or 2 n_samples in complex mode) largest can be
    nonzero; they are the eigenvalues of O O^H, which is cheaper to diagonalize
    when there are more parameters than samples. Real parameters only (the
    networks here); holomorphic (complex-parameter) states are not supported.
    """
    if any(jnp.iscomplexobj(p) for p in jax.tree_util.tree_leaves(vstate.parameters)):
        raise NotImplementedError("qgt_spectrum needs real parameters")
    jac = nk.optimizer.qgt.QGTJacobianDense(vstate, chunk_size=chunk_size).O
    jac = jnp.reshape(jac, (-1, jac.shape[-1]))  # complex mode: Re and Im rows
    rows, cols = jac.shape
    small = jac @ jnp.conj(jac.T) if rows <= cols else jnp.conj(jac.T) @ jac
    eigenvalues = np.linalg.eigvalsh(np.asarray(small))[::-1]
    return np.clip(eigenvalues, 0.0, None)


def effective_rank(eigenvalues, relative_threshold):
    """Number of eigenvalues above relative_threshold * the largest."""
    return int(np.sum(eigenvalues > relative_threshold * eigenvalues[0]))


def participation_ratio(eigenvalues):
    """(sum lambda)^2 / sum lambda^2: how many directions carry the curvature."""
    return float(eigenvalues.sum() ** 2 / np.sum(eigenvalues**2))


def _centered(phase):
    mean = np.angle(np.mean(np.exp(1j * phase)))
    return np.angle(np.exp(1j * (phase - mean)))
