"""
Autoregressive MLP: MADE (Germain et al. 2015) on the lattice spins.

Every hidden neuron k gets a degree m_k in [0, U - 2] (cyclic, deterministic);
with the unit rank r(i) of every input spin and r(u) of every output unit:

    input i  -> hidden k    allowed iff r(i) <= m_k
    hidden k -> hidden k'   allowed iff m_k <= m_k'
    hidden k -> output u    allowed iff m_k < r(u)

so the output of unit u depends only on spins of earlier units. The last
masked layer gives `head_d` features per unit for the common AR head.

No LayerNorm on the hidden layers: their neurons have different degrees, and a
norm over them would mix them (breaking the AR property). Unmasked (phase
"full") it is a plain MLP of the whole configuration.
"""

import flax.linen as nn
import jax.numpy as jnp
import numpy as np

from ..base import ARModule
from ..layers import MaskedDense

DTYPE = jnp.float64

ACTIVATIONS = {"swish": nn.swish, "gelu": nn.gelu, "relu": nn.relu, "tanh": jnp.tanh}


class ARMLP(ARModule):
    hidden_alpha: tuple = (2.0,)
    head_d: int = 16
    unit: tuple = (1, 1)
    activation: str = "gelu"

    def unit_shape(self):
        return tuple(self.unit)

    def features(self, x, causal, g):
        B = x.shape[0]
        N = int(np.prod(self.lattice_size))
        act = ACTIVATIONS[self.activation]
        h = x.reshape(B, N)
        deg = g.site_rank()  # degrees of the inputs
        for i, a in enumerate(self.hidden_alpha):
            width = max(int(a * N), 1)
            m = (np.arange(width) % (g.U - 1)) if g.U > 1 else -np.ones(width, int)
            mask = (deg[:, None] <= m[None, :]) if causal else None
            h = act(MaskedDense(width, name=f"Dense_{i}")(h, mask))
            deg = m
        out_rank = np.repeat(g.rank, self.head_d)  # (U * head_d,), unit-major
        mask = (deg[:, None] < out_rank[None, :]) if causal else None
        h = MaskedDense(g.U * self.head_d, name="Dense_out")(h, mask)
        return h.reshape(B, g.U, self.head_d)
