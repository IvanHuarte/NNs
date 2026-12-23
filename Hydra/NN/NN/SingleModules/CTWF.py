"""
CTWF: the convolutional transformer wave function of Chen, Naik and Heyl,
arXiv:2503.10462 (Fig. 1 and Eq. (1)), and PairComplexHead, its output.

Network (Fig. 1a) on spins s = +-1, input (B, L0, L1, 1):

    x = Embedding(s)                            3x3 circular convolution, 1 -> c
    for block i = 0 .. n-1:                     sub-blocks k = 3i, 3i+1, 3i+2
        x = x + ConvUnit(x / sqrt(3i + 1))
        x = x + MHSA(x / sqrt(3i + 2))
        x = x + IRFFN(x / sqrt(3i + 3))
    x = x / sqrt(3n + 1)                        CTWF output, (B, L0, L1, c)
    z_j(r) = x_j(r) + i x_{j+c/2}(r), j < c/2   PairComplexHead
    psi_k(s) = sum_r chi_k(r) sum_j exp(z_j(r)) Sequivariant, phase_mode "site"

"Norm" in Fig. 1 divides by the expected standard deviation at
initialization, counting one unit of variance for the embedding and one for
each sub-block added to the residual stream: sub-block k receives
x / sqrt(k + 1) and the network returns x / sqrt(3n + 1). No LayerNorm.

Sub-blocks (Fig. 1b), the residual branches:

    ConvUnit   Conv_KxK(gelu(x))
    MHSA       W_O concat_h A_h,  A_h = softmax((Q_h K_h^T + P_h) / sqrt(d)) V_h,
               Eq. (1), with Q_h = x W_h^Q, K_h = x W_h^K, V_h = x W_h^V
               (c -> d) and the relative positional encoding
               P_h[i, j] = p_h[(r_i - r_j) mod (L0, L1)], one L0 x L1 table p_h
               per head and block
    IRFFN      Conv_1x1(gelu(DWConv_KxK(gelu(Conv_1x1(x))))), 4c hidden channels,
               the middle convolution depthwise

Every operation commutes with the translations of the periodic lattice
(stride 1, circular padding, relative positions), so Sequivariant with
phase_mode "site" projects the network onto any momentum k without extra
forward passes; at k = 0 its output is the "Sum" of Fig. 1a (the paper
averages over channels and sites, a constant factor dropped here). The point
group and the spin flip (the 16 operations of the paper) come from the C4v
and Z2 wrappers.

Details that Fig. 1 and the text leave open, as implemented:
    * embedding kernel 3x3, stride 1; the Conv Unit and depthwise kernels are
      `kernel` (3x3 in Fig. 1);
    * biases in the embedding, the Conv Unit and the three IRFFN
      convolutions; none in Q, K, V and W_O;
    * GELU with the tanh approximation (flax and jax default);
    * one residual connection around each sub-block, none inside the IRFFN;
    * pair complex: the first c/2 channels are the real parts;
    * initialization: LeCun normal for the embedding, Q, K, V, W_O and the
      depthwise kernel, He normal for the Conv Unit and the two 1x1 IRFFN
      convolutions (truncated normals), zero biases and p_h = 0.
With these the 10x10 network of the paper (n = 5, c = 48, d = 12, h = 4) has
the 255440 parameters it reports, and the 6x6 one of Table I (n = 1, c = 18,
d = 9, h = 2) its 7884 (7812 without P).
"""

import math

import flax.linen as nn
import jax
import jax.numpy as jnp
import jax.typing as jt
import numpy as np
from netket.jax import logsumexp_cplx

from ...toolbox import DepthwiseConv

DTYPE = jnp.float64  # switched by NN.precision.set_network_dtype

EMBEDDING_KERNEL = (3, 3)
IRFFN_EXPANSION = 4  # hidden channels of the IRFFN per channel (Fig. 1b)

he_normal = nn.initializers.he_normal
lecun_normal = nn.initializers.lecun_normal


def input_std(sub_block_index: int) -> float:
    """Expected std at initialization of the input of sub-block k: sqrt(k + 1).

    A Python float: a NumPy scalar would promote float32 activations to float64.
    """
    return math.sqrt(sub_block_index + 1)


def relative_position_index(grid: tuple[int, int]) -> np.ndarray:
    """
    (N, N) index of the displacement r_i - r_j, taken modulo the periodic
    grid (L0, L1), into the flattened L0 x L1 table p (sites in row-major
    order, r = (y, x)).
    """
    n_rows, n_cols = grid
    y, x = np.divmod(np.arange(n_rows * n_cols), n_cols)
    dy = (y[:, None] - y[None, :]) % n_rows
    dx = (x[:, None] - x[None, :]) % n_cols
    return dy * n_cols + dx


class ConvUnit(nn.Module):
    """Residual branch Conv_KxK(gelu(x)), circular padding."""

    kernel: tuple[int, int]

    @nn.compact
    def __call__(self, x: jt.ArrayLike) -> jt.ArrayLike:
        return nn.Conv(
            x.shape[-1],
            tuple(self.kernel),
            padding="CIRCULAR",
            kernel_init=he_normal(),
            dtype=DTYPE,
            param_dtype=DTYPE,
            name="conv",
        )(nn.gelu(x))


class MultiHeadSelfAttention(nn.Module):
    """Residual branch W_O concat_h softmax((Q_h K_h^T + P_h) / sqrt(d)) V_h, Eq. (1)."""

    n_heads: int
    head_dim: int
    relative_positions: bool = True

    @nn.compact
    def __call__(self, x: jt.ArrayLike) -> jt.ArrayLike:
        B, H, W, C = x.shape
        n_tokens, h, d = H * W, self.n_heads, self.head_dim

        def projection(name):
            return nn.Dense(
                h * d,
                use_bias=False,
                kernel_init=lecun_normal(),
                dtype=DTYPE,
                param_dtype=DTYPE,
                name=name,
            )

        tokens = x.reshape(B, n_tokens, C)
        query = projection("query")(tokens).reshape(B, n_tokens, h, d)
        key = projection("key")(tokens).reshape(B, n_tokens, h, d)
        value = projection("value")(tokens).reshape(B, n_tokens, h, d)

        logits = jnp.einsum("bihd,bjhd->bhij", query, key)
        if self.relative_positions:
            table = self.param(
                "position_encoding", nn.initializers.zeros_init(), (h, H, W), DTYPE
            )
            encoding = table.reshape(h, n_tokens)[:, relative_position_index((H, W))]
            logits = logits + encoding[None]
        weights = nn.softmax(logits / math.sqrt(d), axis=-1)

        heads = jnp.einsum("bhij,bjhd->bihd", weights, value)
        return nn.Dense(
            C,
            use_bias=False,
            kernel_init=lecun_normal(),
            dtype=DTYPE,
            param_dtype=DTYPE,
            name="out",
        )(heads.reshape(B, H, W, h * d))


class InvertedResidualFFN(nn.Module):
    """Residual branch Conv_1x1(gelu(DWConv_KxK(gelu(Conv_1x1(x))))), 4C hidden."""

    kernel: tuple[int, int]

    @nn.compact
    def __call__(self, x: jt.ArrayLike) -> jt.ArrayLike:
        n_channels = x.shape[-1]
        y = nn.Dense(
            IRFFN_EXPANSION * n_channels,
            kernel_init=he_normal(),
            dtype=DTYPE,
            param_dtype=DTYPE,
            name="expand",
        )(x)
        y = DepthwiseConv(
            kernel_size=tuple(self.kernel),
            use_bias=True,
            kernel_init=lecun_normal(),
            dtype=DTYPE,
            param_dtype=DTYPE,
            name="depthwise",
        )(nn.gelu(y))
        return nn.Dense(
            n_channels,
            kernel_init=he_normal(),
            dtype=DTYPE,
            param_dtype=DTYPE,
            name="project",
        )(nn.gelu(y))


class CTWF(nn.Module):
    """
    Convolutional transformer wave function backbone (see the module docstring).

    Input (B, L0, L1, 1); output the normalized grid (B, L0, L1, channels),
    equivariant under every translation. Use it under Sequivariant with
    PairComplexHead and phase_mode "site".

        n_blocks            n, blocks [Conv Unit, MHSA, IRFFN]
        channels            c, token (channel) dimension
        n_heads             h, attention heads
        head_dim            d, dimension of Q, K, V per head (the paper: c / h)
        kernel              Conv Unit and IRFFN depthwise kernel (3x3)
        relative_positions  P_h in Eq. (1) (False: plain softmax attention)
    """

    n_blocks: int
    channels: int
    n_heads: int
    head_dim: int
    kernel: tuple[int, int] = (3, 3)
    relative_positions: bool = True

    @nn.compact
    def __call__(self, x: jt.ArrayLike) -> jt.ArrayLike:
        x = nn.Conv(
            self.channels,
            EMBEDDING_KERNEL,
            padding="CIRCULAR",
            kernel_init=lecun_normal(),
            dtype=DTYPE,
            param_dtype=DTYPE,
            name="embedding",
        )(x.astype(DTYPE))

        sub_blocks = []
        for i in range(self.n_blocks):
            sub_blocks += [
                ConvUnit(self.kernel, name=f"conv_unit{i}"),
                MultiHeadSelfAttention(
                    self.n_heads,
                    self.head_dim,
                    self.relative_positions,
                    name=f"attention{i}",
                ),
                InvertedResidualFFN(self.kernel, name=f"irffn{i}"),
            ]
        for k, sub_block in enumerate(sub_blocks):
            x = x + sub_block(x / input_std(k))
        return x / input_std(len(sub_blocks))


class PairComplexHead(nn.Module):
    """
    Per-site log-amplitudes of a real grid x (B, H, W, C), C even, for
    Sequivariant phase_mode "site" (no parameters):

        z_j = x_j + i x_{j + C/2}  (j < C/2),    F = log sum_j exp(z_j)  (B, H, W)

    so that psi_k(s) = sum_r chi_k(r) sum_j exp(z_j(r)). Complex in the
    precision of x.
    """

    @nn.compact
    def __call__(self, x: jt.ArrayLike) -> jt.ArrayLike:
        n_channels = x.shape[-1]
        if n_channels % 2:
            raise ValueError(
                f"PairComplexHead pairs channels into real and imaginary parts: "
                f"it needs an even number of channels, got {n_channels}"
            )
        half = n_channels // 2
        z = jax.lax.complex(x[..., :half], x[..., half:])
        return logsumexp_cplx(z, axis=-1)
