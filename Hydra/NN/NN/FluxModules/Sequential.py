from typing import Tuple

import flax.linen as nn
import jax.numpy as jnp

from ..SingleModules.ConfigurationHead import apply_head


class Sequential(nn.Module):
    """
    Flax module that applies its modules in order. A ConfigurationHead
    (BackflowPairingHead) as the last module also receives the input
    configuration.
    """

    Seq: Tuple[nn.Module, ...]

    def setup(self):

        self.seq = self.Seq

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        if not self.seq:
            return x

        configuration = x
        for module in self.seq[:-1]:
            x = module(x)

        return apply_head(self.seq[-1], x, configuration)
