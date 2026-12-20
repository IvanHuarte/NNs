"""
C4v wrapper with "momentum": projection onto an irrep of the little group G_q.

Run (CPU is enough):
    JAX_PLATFORMS=cpu .venv/bin/python -m pytest pytests/test_equivariance/test_little_group_wrapper.py -q
"""

import os
import sys

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))
from Hydra.little_groups import POINT_OPERATION_NAMES, little_group
from Hydra.NN.NN.Symm.C4v import C4v, c4v_images

L = 4


class Generic(nn.Module):
    """A log-amplitude with no symmetry at all."""

    @nn.compact
    def __call__(self, x):
        v = x.reshape(x.shape[0], -1)
        a = self.param("a", nn.initializers.normal(1.0), (v.shape[1],))
        b = self.param("b", nn.initializers.normal(1.0), (v.shape[1],))
        return v @ a + 0.3j * jnp.sin(v @ b)


def configurations(n, seed=0):
    rng = np.random.default_rng(seed)
    return jnp.asarray(rng.choice([-1.0, 1.0], size=(n, L, L, 1)))


def evaluate(momentum, irrep, x):
    model = C4v(C4vWrap=Generic(), irrep=irrep, momentum=momentum)
    params = model.init(jax.random.PRNGKey(1), x)
    return model.apply(params, x)


def test_gamma_momentum_matches_the_c4v_wrapper():
    """At q = (0, 0) G_q is C4v: the same state, normalized by 1/|G| = 1/8."""
    x = configurations(16)
    for irrep in ("A1", "A2", "B1", "B2"):
        old = evaluate(None, irrep, x)
        new = evaluate((0, 0), irrep, x)
        # log psi is defined up to 2 pi i: compare the amplitudes, on the scale
        # of the largest (some vanish by symmetry and keep only rounding noise)
        old, new = jnp.exp(old) / 8, jnp.exp(new)
        np.testing.assert_allclose(new, old, rtol=0, atol=1e-12 * np.abs(old).max())


@pytest.mark.parametrize("irrep", ["A1", "A2", "B1", "B2"])
def test_x_point_transforms_with_its_character(irrep):
    """At q = (L/2, 0) (C2v): psi(h s) = chi(h) psi(s) for every h in G_q."""
    group = little_group((L, L), (L // 2, 0))
    assert group.name == "C2v"
    chi = dict(zip(group.operation_names, group.irrep(irrep).characters))
    x = configurations(32)
    psi = jnp.exp(evaluate((L // 2, 0), irrep, x))
    images = c4v_images(x)
    for name, character in chi.items():
        psi_h = jnp.exp(
            evaluate((L // 2, 0), irrep, images[POINT_OPERATION_NAMES.index(name)])
        )
        np.testing.assert_allclose(
            psi_h, character * psi, rtol=0, atol=1e-12 * np.abs(psi).max()
        )


def test_unknown_irrep_is_refused():
    with pytest.raises(ValueError, match="no irrep"):
        evaluate((L // 2, 0), "E", configurations(2))


def test_float32_network_stays_complex64():
    """The projector weights do not promote a float32 network to complex128."""

    class Single(nn.Module):
        @nn.compact
        def __call__(self, x):
            v = x.reshape(x.shape[0], -1).astype(jnp.float32)
            a = self.param("a", nn.initializers.normal(1.0), (v.shape[1],), jnp.float32)
            return (v @ a).astype(jnp.complex64)

    x = configurations(4).astype(jnp.float32)
    model = C4v(C4vWrap=Single(), irrep="B1", momentum=(L // 2, 0))
    out = model.apply(model.init(jax.random.PRNGKey(0), x), x)
    assert out.dtype == jnp.complex64
