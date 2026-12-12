"""float32-Jacobian NTK update (srt_float32.py) against netket's srt.

The test model has float64 parameters cast to float32 on entry, as the mixed-precision networks
(Hydra/NN/precision.py): its derivatives are float32 numbers, so storing them in float32 is exact and the two
updates may differ only by the float64 summation order (tolerance 1e-9 relative).
"""

import os
import sys

import flax.linen as nn
import jax
import jax.numpy as jnp
import netket as nk
import numpy as np
import optax
import pytest
from netket._src.ngd.sr_srt_common import srt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from Hydra.VMC.drivers.netket.srt_float32 import srt_float32_jacobian  # noqa: E402
from Hydra.VMC.drivers.netket.vmc_sr import (  # noqa: E402
    Float32JacobianError,
    VMC_SR_netket,
)

N_SITES = 6
N_SAMPLES = 64
RTOL = 1e-9


class Float32Net(nn.Module):
    """log psi from float32 arithmetic on float64 parameters (complex output unless is_real)."""

    is_real: bool = False

    @nn.compact
    def __call__(self, x):
        x = x.astype(jnp.float32)
        h = jnp.tanh(nn.Dense(5, param_dtype=jnp.float64, dtype=jnp.float32)(x))
        amp = jnp.sum(
            nn.Dense(1, param_dtype=jnp.float64, dtype=jnp.float32)(h), axis=-1
        )
        if self.is_real:
            return amp.astype(jnp.float64)
        phase = jnp.sum(
            nn.Dense(1, param_dtype=jnp.float64, dtype=jnp.float32)(h), axis=-1
        )
        return (amp + 1j * phase).astype(jnp.complex128)


@pytest.fixture(scope="module")
def batch():
    keys = jax.random.split(jax.random.PRNGKey(3), 2)
    samples = jax.random.choice(keys[0], jnp.array([-1.0, 1.0]), (N_SAMPLES, N_SITES))
    e_loc = jax.random.normal(keys[1], (N_SAMPLES,)) + 1j * jax.random.normal(
        keys[0], (N_SAMPLES,)
    )
    return samples, e_loc


def _flat(tree):
    return np.concatenate([np.ravel(x) for x in jax.tree_util.tree_leaves(tree)])


@pytest.mark.parametrize("is_real", [False, True])
# param_block 7: several blocks, the last one shifted back over counted columns; 10_000: a single block
@pytest.mark.parametrize("param_block", [7, 10_000])
def test_matches_netket_srt(batch, is_real, param_block):
    samples, e_loc = batch
    model = Float32Net(is_real=is_real)
    params = model.init(jax.random.PRNGKey(0), samples)["params"]
    mode = "real" if is_real else "complex"
    kw = dict(
        diag_shift=1e-3,
        solver_fn=nk.optimizer.solver.cholesky,
        mode=mode,
        chunk_size=16,
    )
    expected, _, _ = srt(model.apply, e_loc, params, {}, samples, **kw)
    got, _ = srt_float32_jacobian(
        model.apply, e_loc, params, {}, samples, param_block=param_block, **kw
    )
    np.testing.assert_allclose(
        _flat(got),
        _flat(expected),
        rtol=RTOL,
        atol=RTOL * np.abs(_flat(expected)).max(),
    )


def _driver(jacobian_dtype, on_the_fly=False):
    hi = nk.hilbert.Spin(0.5, N_SITES)
    H = nk.operator.Ising(hi, nk.graph.Chain(N_SITES), h=1.0)
    vs = nk.vqs.MCState(
        nk.sampler.MetropolisLocal(hi),
        Float32Net(),
        n_samples=N_SAMPLES,
        seed=1,
        sampler_seed=2,
    )
    setup = {
        "linear_solver": "cholesky_with_fallback",
        "use_ntk": True,
        "on_the_fly": on_the_fly,
        "chunk_size_bwd": 16,
        "jacobian_dtype": jacobian_dtype,
    }
    return VMC_SR_netket(H, optax.sgd(0.01), vs, setup, diag_shift=0.01), vs


def test_driver_float32_jacobian_gives_the_netket_step():
    d64, vs64 = _driver("float64")
    d32, vs32 = _driver("float32")
    vs32.parameters, vs32.sampler_state = vs64.parameters, vs64.sampler_state
    vs64.reset(), vs32.reset()
    s64, dp64 = d64.compute_loss_and_update()
    s32, dp32 = d32.compute_loss_and_update()
    assert np.isclose(complex(s64.mean), complex(s32.mean))
    np.testing.assert_allclose(
        _flat(dp32), _flat(dp64), rtol=RTOL, atol=RTOL * np.abs(_flat(dp64)).max()
    )


def test_float32_jacobian_refuses_on_the_fly():
    with pytest.raises(Float32JacobianError, match="on_the_fly"):
        _driver("float32", on_the_fly=True)
