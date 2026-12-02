"""
Masked (causal) layers of the autoregressive modules.

Every layer takes its causal mask as a call argument (numpy bool array, a
constant of the traced graph; None = unmasked). With mask=None each layer is
the translation-equivariant layer of Hydra.NN.NN it mirrors (circular
convolutions, circulant positional attention), with the same parameter names
and shapes, so the unmasked pass of an AR module is the equivariant network.

Masks come from Hydra.NN.ARNN.ordering (rank masks): they keep the AR
property for any ordering, also across the periodic boundary.

DTYPE is switched by Hydra.NN.precision (config0 "network_dtype").
"""

from collections.abc import Callable

import flax.linen as nn
import jax.numpy as jnp
import numpy as np

DTYPE = jnp.float64

# large finite negative logit: exp() underflows to 0 also in float32, no NaN
NEG = -1e9


def circulant_index(grid):
    """(U, U) flat index into a (Hu, Wu) array: idx[p, q] = (q - p) mod grid."""
    Hu, Wu = grid
    r, c = np.divmod(np.arange(Hu * Wu), Wu)
    dr = (r[None, :] - r[:, None]) % Hu
    dc = (c[None, :] - c[:, None]) % Wu
    return dr * Wu + dc


class MaskedDense(nn.Module):
    """Dense layer with a fixed connectivity mask (in, out) (MADE)."""

    features: int
    use_bias: bool = True
    kernel_init: Callable = nn.initializers.lecun_normal()

    @nn.compact
    def __call__(self, x, mask=None):
        k = self.param("kernel", self.kernel_init, (x.shape[-1], self.features), DTYPE)
        if mask is not None:
            k = k * jnp.asarray(mask, DTYPE)
        y = jnp.dot(x.astype(DTYPE), k)
        if self.use_bias:
            y = y + self.param("bias", nn.initializers.zeros, (self.features,), DTYPE)
        return y


# masked convolutions as one dense matrix while (Hi Wi C) x (Ho Wo F) stays below this many entries
# (one GEMM; CPU 4x4: 5x faster forward, 13x faster gradient than a sum over taps); im2col above it
DENSE_CONV_MAX = 1 << 22


def conv_taps(in_shape, kernel, strides):
    """
    Static structure of a circular convolution (flax CIRCULAR convention):
    flat input site read by every (output position, tap), shape (Ho, Wo, kh kw).
    """
    (Hi, Wi), (kh, kw), (sh, sw) = in_shape, kernel, strides
    lh, lw = (kh - 1) // 2, (kw - 1) // 2
    r = (
        np.arange(Hi // sh)[:, None, None, None] * sh
        + np.arange(kh)[None, None, :, None]
        - lh
    ) % Hi
    c = (
        np.arange(Wi // sw)[None, :, None, None] * sw
        + np.arange(kw)[None, None, None, :]
        - lw
    ) % Wi
    return (r * Wi + c).reshape(Hi // sh, Wi // sw, kh * kw)


def conv_scatter(in_shape, kernel, strides, mask):
    """
    (P_out, T, Q_in) numpy: A[p, t, q] = mask(p, t) [tap t of output p reads input q].
    The masked convolution is y_p = sum_{t, q} A[p, t, q] x_q k_t.
    """
    idx = conv_taps(in_shape, kernel, strides)
    Ho, Wo, T = idx.shape
    P, Q = Ho * Wo, in_shape[0] * in_shape[1]
    m = np.ones((P, T)) if mask is None else np.asarray(mask, float).reshape(P, T)
    A = np.zeros((P, T, Q))
    A[np.arange(P)[:, None], np.arange(T)[None, :], idx.reshape(P, T)] = m
    return A


class RankConv(nn.Module):
    """
    Circular 2D convolution with a causal mask per output position and tap.

    x (B, Hi, Wi, C) -> (B, Hi / sh, Wi / sw, features). mask (Ho, Wo, kh, kw)
    from ordering.conv_rank_mask, or None: then it equals
    nn.Conv(features, kernel, strides, padding="CIRCULAR") (same parameters).
    Small layers run as one masked dense matrix (DENSE_CONV_MAX), larger ones
    as im2col (one gather + one GEMM).
    """

    features: int
    kernel: tuple = (3, 3)
    strides: tuple = (1, 1)
    use_bias: bool = True

    @nn.compact
    def __call__(self, x, mask=None):
        kh, kw = self.kernel
        B, Hi, Wi, C = x.shape
        F = self.features
        k = self.param("kernel", nn.initializers.lecun_normal(), (kh, kw, C, F), DTYPE)
        x = x.astype(DTYPE)
        k = k.reshape(kh * kw, C, F)
        Ho, Wo = Hi // self.strides[0], Wi // self.strides[1]
        if Hi * Wi * C * Ho * Wo * F <= DENSE_CONV_MAX:
            A = jnp.asarray(
                conv_scatter((Hi, Wi), self.kernel, self.strides, mask), DTYPE
            )
            W = jnp.einsum("ptq,tcf->qcpf", A, k).reshape(Hi * Wi * C, Ho * Wo * F)
            out = jnp.dot(x.reshape(B, -1), W).reshape(B, Ho, Wo, F)
        else:
            idx = conv_taps((Hi, Wi), self.kernel, self.strides)
            patches = x.reshape(B, Hi * Wi, C)[:, idx]  # (B, Ho, Wo, T, C)
            if mask is not None:
                m = np.asarray(mask, float).reshape(Ho, Wo, kh * kw)
                patches = patches * jnp.asarray(m, DTYPE)[None, :, :, :, None]
            out = jnp.einsum("bhwtc,tcf->bhwf", patches, k)
        if self.use_bias:
            out = out + self.param("bias", nn.initializers.zeros, (F,), DTYPE)
        return out


class RankDepthwiseConv(nn.Module):
    """
    Depthwise circular convolution (no bias) with a causal mask per output
    position and tap, mask (H, W, kh, kw). Parameter "kernel" (kh, kw, 1, C)
    as Hydra.NN.toolbox.DepthwiseConv. One masked (HW, HW) matrix per channel.
    """

    kernel_size: tuple = (3, 3)

    @nn.compact
    def __call__(self, x, mask=None):
        kh, kw = self.kernel_size
        B, H, W, C = x.shape
        k = self.param("kernel", nn.initializers.lecun_normal(), (kh, kw, 1, C), DTYPE)
        x = x.astype(DTYPE)
        A = jnp.asarray(conv_scatter((H, W), self.kernel_size, (1, 1), mask), DTYPE)
        Wd = jnp.einsum("ptq,tc->qpc", A, k.reshape(kh * kw, C))  # (Q, P, C)
        return jnp.einsum("bqc,qpc->bpc", x.reshape(B, H * W, C), Wd).reshape(
            B, H, W, C
        )


class MaskedAffinity(nn.Module):
    """y_p = sum_q alpha(q - p) mask[p, q] x_q: ViT2D's AffinityPosWeight on (B, U, C)."""

    grid: tuple

    @nn.compact
    def __call__(self, x, mask=None):
        Hu, Wu = self.grid
        alpha = self.param(
            "alpha_delta",
            nn.initializers.truncated_normal(stddev=np.sqrt(1.0 / Wu)),
            (Hu, Wu),
            DTYPE,
        )
        W = alpha.reshape(-1)[circulant_index(self.grid)]  # (U, U)
        if mask is not None:
            W = W * jnp.asarray(mask, DTYPE)
        return jnp.einsum("pq,bqc->bpc", W, x.astype(DTYPE))


class MaskedPositionalHead(nn.Module):
    grid: tuple
    head_size: int

    @nn.compact
    def __call__(self, x, mask=None):
        v = nn.Dense(self.head_size, use_bias=False, dtype=DTYPE, param_dtype=DTYPE)(x)
        return MaskedAffinity(self.grid, name="AffinityPosWeight_0")(v, mask)


class MaskedPositionalAttention(nn.Module):
    """
    Multi-head factored (positional) attention of ViT2D with a causal mask:

        y_p = sum_q alpha_h(q - p) mask[p, q] V_h x_q        (per head h)

    x (B, U, d) on a unit grid `grid` (U = Hu Wu, row-major). alpha is the
    circulant attention of ViT2D, with its parameter tree (PositionalHead_h /
    Dense_0, AffinityPosWeight_0 / alpha_delta), so with mask=None this is
    ViT2D's MultiHeadPositionalAttention.
    """

    grid: tuple
    n_heads: int
    head_size: int

    @nn.compact
    def __call__(self, x, mask=None):
        heads = [
            MaskedPositionalHead(self.grid, self.head_size, name=f"PositionalHead_{h}")
            for h in range(self.n_heads)
        ]
        return jnp.concatenate([h(x, mask) for h in heads], axis=-1)


class MaskedSelfAttention(nn.Module):
    """
    Softmax self-attention over units with a causal mask (U, U) (inclusive
    masks: every unit sees itself, so no row is empty). q, k, v (B, h, U, dh).
    """

    @nn.compact
    def __call__(self, q, k, v, mask=None):
        logits = jnp.matmul(q, jnp.swapaxes(k, -2, -1)) / jnp.sqrt(q.shape[-1]).astype(
            q.dtype
        )
        if mask is not None:
            logits = jnp.where(
                jnp.asarray(mask)[None, None], logits, jnp.asarray(NEG, logits.dtype)
            )
        return jnp.matmul(nn.softmax(logits, axis=-1), v)


class CausalMeanPool(nn.Module):
    """
    Causal global context: y_p = Dense(mean_{q: mask[p, q]} x_q), zero if the
    mask row is empty. A cheap global term that removes the blind spots of
    stacked local masked convolutions. x (B, U, C).
    """

    features: int

    @nn.compact
    def __call__(self, x, mask=None):
        if mask is None:
            pooled = jnp.broadcast_to(x.mean(axis=1, keepdims=True), x.shape)
        else:
            m = jnp.asarray(mask, DTYPE)
            cnt = jnp.maximum(m.sum(axis=1), 1.0)[None, :, None]
            pooled = jnp.einsum("pq,bqc->bpc", m, x.astype(DTYPE)) / cnt
        return nn.Dense(self.features, dtype=DTYPE, param_dtype=DTYPE)(pooled)
