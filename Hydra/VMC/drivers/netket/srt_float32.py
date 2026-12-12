"""
NTK (minSR) update with the Jacobian stored in float32 and everything else in float64.

netket's srt keeps the centered Jacobian O (2 N_samples x N_params in complex mode) in the dtype of the
parameters, float64 in the mixed-precision networks (Hydra/NN/precision.py), and the product O O^T makes a
second copy of it: 2 x 2 x 2048 x 115980 x 8 B = 7.1 GiB for a 6x6 CvT3, more than an RTX 3080 holds.

A float32 network gives float32 derivatives (the float64 parameters are cast on entry), so storing O in float32
loses nothing. Here O is kept uncentered in float32 (one copy, built in chunks of samples), and the NTK
O O^T, the centering, the solve and O^T a are done in float64, in blocks of PARAM_BLOCK parameters: the float64
work memory is 2 N_samples x PARAM_BLOCK, not 2 N_samples x N_params. Same equations as netket's srt (no
momentum, no proj_reg, no importance weights, real parameters only).
"""

from collections.abc import Callable
from functools import partial

import jax
import jax.numpy as jnp
import netket.jax as nkjax
from jax.flatten_util import ravel_pytree

# parameters per float64 block of the NTK: 2 x 4096 samples x 4096 x 8 B = 268 MB
PARAM_BLOCK = 4096


class Float32JacobianError(ValueError):
    """The float32-Jacobian NTK update cannot run with these settings."""


@partial(
    jax.jit,
    static_argnames=("log_psi", "solver_fn", "mode", "chunk_size", "param_block"),
)
def srt_float32_jacobian(
    log_psi,
    local_grad,
    parameters,
    model_state,
    samples,
    *,
    diag_shift,
    solver_fn: Callable,
    mode: str,
    chunk_size: int | None = None,
    param_block: int = PARAM_BLOCK,
):
    """
    Natural-gradient update dp = O^T (O O^T + diag_shift I)^-1 dv (netket srt, dense Jacobian), with
    O = (d log psi / d theta - <.>) / sqrt(N) and dv = 2 (E_loc - <E_loc>) / sqrt(N); in complex mode the rows
    of O and dv are [Re x1, Im x1, Re x2, ...].

    samples: (N, n_sites); local_grad: N local energies (forces); chunk_size: samples per Jacobian chunk
    (N must be a multiple). Returns (dp with the structure of parameters, solver info dict).
    """
    if any(jnp.iscomplexobj(p) for p in jax.tree_util.tree_leaves(parameters)):
        raise Float32JacobianError(
            "complex parameters are not supported, use the netket srt"
        )
    n_samples = samples.shape[0]
    chunk = chunk_size or n_samples
    if n_samples % chunk:
        raise Float32JacobianError(
            f"n_samples = {n_samples} is not a multiple of chunk_size = {chunk}"
        )

    jac = _float32_jacobian(
        log_psi, parameters, model_state, samples, mode=mode, chunk=chunk
    )
    dv = _force_vector(local_grad, mode)
    blocks = _ParameterBlocks(jac, min(param_block, jac.shape[-1]))

    def add_gram(i, ntk):
        o = blocks.rows(i)
        return ntk + o @ o.T

    ntk = jax.lax.fori_loop(
        0, blocks.n_blocks, add_gram, jnp.zeros((dv.shape[0],) * 2, jnp.float64)
    )
    shifted = ntk + diag_shift * jnp.eye(ntk.shape[0], dtype=ntk.dtype)
    solution = solver_fn(shifted, dv)
    solution, info = solution if isinstance(solution, tuple) else (solution, None)

    def add_update(i, updates):
        start = blocks.start(i)
        old = jax.lax.dynamic_slice(updates, (start,), (blocks.size,))
        return jax.lax.dynamic_update_slice(
            updates, old + blocks.rows(i).T @ solution, (start,)
        )

    updates = jax.lax.fori_loop(
        0, blocks.n_blocks, add_update, jnp.zeros(jac.shape[-1], jnp.float64)
    )
    _, unravel = ravel_pytree(parameters)
    return unravel(updates), info or {}


class _ParameterBlocks:
    """Column blocks of equal size of the float32 Jacobian (N, k, P), as centered, normalized float64 rows
    (k N, size). The last block is shifted back to end at P; its columns already counted are zeroed."""

    def __init__(self, jac, size):
        self.jac, self.size = jac, size
        n_params = jac.shape[-1]
        self.n_blocks = -(-n_params // size)
        self._n_params = n_params

    def start(self, i):
        return jnp.minimum(i * self.size, self._n_params - self.size)

    def rows(self, i):
        n, k, _ = self.jac.shape
        start = self.start(i)
        o = jax.lax.dynamic_slice(self.jac, (0, 0, start), (n, k, self.size)).astype(
            jnp.float64
        )
        o = (o - jnp.mean(o, axis=0)) / jnp.sqrt(n)
        is_new = start + jnp.arange(self.size) >= i * self.size
        return (o * is_new).reshape(n * k, self.size)


def _float32_jacobian(log_psi, parameters, model_state, samples, *, mode, chunk):
    """Uncentered d log psi / d theta in float32: (N, 2, P) in complex mode, (N, 1, P) in real mode."""

    def one_chunk(x):
        jac = nkjax.jacobian(
            log_psi, parameters, x, model_state, mode=mode, dense=True, center=False
        )
        return jac.astype(jnp.float32)

    jac = jax.lax.map(one_chunk, samples.reshape(-1, chunk, samples.shape[-1]))
    return jac.reshape(samples.shape[0], -1, jac.shape[-1])


def _force_vector(local_grad, mode):
    e = local_grad.flatten()
    dv = 2.0 * (e - jnp.mean(e)) / jnp.sqrt(e.shape[0])
    if mode == "complex":
        return jnp.stack([dv.real, dv.imag], axis=-1).reshape(-1).astype(jnp.float64)
    if mode == "real":
        return dv.real.astype(jnp.float64)
    raise Float32JacobianError(f"mode = {mode!r}, expected 'complex' or 'real'")
