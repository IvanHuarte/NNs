"""
Marshall wrapper: the exact 4x4 Heisenberg ground state has the Marshall sign
(up to a global sign), and the prior commutes with translations and the spin
flip.

Run (CPU is enough):
    JAX_PLATFORMS=cpu .venv/bin/python -m pytest pytests/test_equivariance/test_marshall.py -q
"""

import os
import sys

import flax.linen as nn
import jax
import jax.numpy as jnp
import netket as nk
import numpy as np

jax.config.update("jax_enable_x64", True)
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))
from Hydra.NN.NN.Symm.Marshall import Marshall

L = 4


class Zero(nn.Module):
    @nn.compact
    def __call__(self, x):
        return jnp.zeros(x.shape[0], dtype=jnp.complex128)


def marshall_sign(x):
    model = Marshall(MarshallWrap=Zero())
    return np.exp(np.asarray(model.apply({}, x))).real


def heisenberg_ground_state():
    graph = nk.graph.Square(L, pbc=True)
    hilbert = nk.hilbert.Spin(0.5, N=graph.n_nodes, total_sz=0)
    hamiltonian = nk.operator.Heisenberg(hilbert, graph, sign_rule=False)
    _, vectors = np.linalg.eigh(hamiltonian.to_dense())
    return np.asarray(hilbert.all_states()).reshape(-1, L, L, 1), vectors[:, 0]


def test_heisenberg_ground_state_has_the_marshall_sign():
    states, psi = heisenberg_ground_state()
    signs = np.sign(psi) * marshall_sign(jnp.asarray(states))
    assert np.all(signs == signs[0])


def test_marshall_commutes_with_translation_and_flip():
    states, _ = heisenberg_ground_state()
    x = jnp.asarray(states[np.random.default_rng(0).choice(len(states), 64)])
    sign = marshall_sign(x)
    for y in (jnp.roll(x, 1, axis=1), jnp.roll(x, 1, axis=2), -x):
        np.testing.assert_array_equal(marshall_sign(y), sign)
