from collections.abc import Callable

import flax.linen as nn
import jax.numpy as jnp

DTYPE = jnp.float64


class ConvBlock(nn.Module):
    """Conv -> LayerNorm -> activation, with optional average pooling.
    Convolution and pooling wrap around the lattice (circular padding), so the
    block is equivariant under the translations by its strides.
    The input shape is expected to be (batch_size, height, width, channels).
    """

    features: int
    kernel: tuple[int, int] = (3, 3)
    strides: tuple[int, int] = (1, 1)
    activation: Callable = nn.swish
    use_pooling: bool = False
    pooling_strides: tuple[int, int] = (1, 1)

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        x = nn.Conv(
            features=self.features,
            kernel_size=self.kernel,
            strides=self.strides,
            padding="CIRCULAR",
            param_dtype=DTYPE,
        )(x)

        x = nn.LayerNorm(
            param_dtype=DTYPE,
        )(x)
        x = self.activation(x)
        # print(f"Shape after ConvBlock: {x.shape}")

        if self.use_pooling:
            # avg_pool has no CIRCULAR padding: wrap-pad by hand, then pool VALID
            pads = [(0, 0)] + [((k - 1) // 2, k // 2) for k in self.kernel] + [(0, 0)]
            x = nn.avg_pool(
                jnp.pad(x, pads, mode="wrap"),
                window_shape=self.kernel,
                strides=self.pooling_strides,
                padding="VALID",
            )

        # print(f"Shape after pooling (if applied): {x.shape}")
        return x


class CNN(nn.Module):
    """
    Convolutional network: one ConvBlock per entry of channels.

    Input (B, L0, L1, 1) or (B, L0 * L1). Output:
    - final_architecture None: the grid (B, H', W', C), H' = L0 / s_y and
      W' = L1 / s_x, with (s_y, s_x) the product of strides and pooling
      strides. It is equivariant under the translations by (s_y, s_x), so the
      CNN is a backbone for Sequivariant (coset (s_y, s_x)); heads that pool
      tokens flatten it to (B, H' W', C).
    - final_architecture tuple: sum over the grid, then one Dense layer per
      entry: (B, final_architecture[-1]), or (B, C) with ().
    """

    lattice_size: tuple[int, int]  # Size of the input image (height, width)

    "CNN parameters"
    channels: tuple[int, ...]  # Features for each convolutional block
    strides: tuple[tuple[int, int], ...]
    kernel: tuple[int, int] = (3, 3)  # Size of the convolutional filter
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

        if self.final_architecture is None:
            return x

        x = x.reshape(B, -1, x.shape[-1]).sum(axis=1)
        for hi in self.final_architecture:
            x = nn.Dense(features=hi, param_dtype=DTYPE)(x)
        return x
