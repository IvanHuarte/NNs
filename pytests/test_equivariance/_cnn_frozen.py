"""
Frozen copy of CNN.CNN while it flattened its output: (B, N', C) with
final_architecture=None. Reference for test_CNN: the heads after the current
CNN, which returns the grid (B, H', W', C), must give bit-for-bit the same
log psi, with the same parameter names.
"""

import flax.linen as nn
import jax.numpy as jnp

from Hydra.NN.NN.SingleModules.CNN import ConvBlock


class CNN(nn.Module):
    lattice_size: tuple[int, int]
    channels: tuple[int, ...]
    strides: tuple[tuple[int, int], ...]
    kernel: tuple[int, int] = (3, 3)
    use_pooling: bool = False
    pooling_strides: tuple[int, int] = (1, 1)
    final_architecture: tuple[int, ...] | None = None

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        x = x.reshape((-1, *self.lattice_size, 1))
        B = x.shape[0]
        for i in range(len(self.channels)):
            x = ConvBlock(
                features=self.channels[i],
                strides=self.strides[i],
                kernel=self.kernel,
                use_pooling=self.use_pooling,
                pooling_strides=self.pooling_strides[i],
            )(x)
        x = x.reshape(B, -1, x.shape[-1])
        if self.final_architecture is None:
            return x
        x = x.reshape(B, -1, x.shape[-1]).sum(axis=1)
        for hi in self.final_architecture:
            x = nn.Dense(features=hi, param_dtype=jnp.float64)(x)
        return x
