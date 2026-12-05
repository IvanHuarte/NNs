"""
Autoregressive CvT3: Hydra.NN.NN.CvT3 with causal masks.

The AR unit is the token of the first stage (its stride, e.g. 2x2 spins,
K = 16 outcomes); later stages must keep the resolution (stride 1).

    stage 0 embedding   circular conv spins -> tokens (kernel, stride), with a
                        STRICT mask: token p reads only spins of tokens with
                        rank < rank p (its own patch is excluded). No residual
                        goes around it, so the stream of p never carries its
                        own spins; the first token gets the conv bias only.
    later embeddings    circular convs token -> token, inclusive mask
    blocks              ConvProjectionBlock: depthwise convs of Q/K/V with an
                        inclusive conv mask, softmax attention with an
                        inclusive token mask (every token sees itself: no empty
                        softmax row), FFN per token

Same parameter tree as CvT3. Unmasked (phase "full"), the network is CvT3 on
the same weights: equivariant under translations by the stride.
"""

import flax.linen as nn
import jax.numpy as jnp

from ...toolbox import MultiLayerPerceptron
from ..base import ARModule, unit_layer_norm
from ..layers import MaskedAffinity, MaskedSelfAttention, RankConv, RankDepthwiseConv
from ..ordering import conv_rank_mask, rank_mask

DTYPE = jnp.float64

ACTIVATIONS = {
    "swish": nn.swish,
    "gelu": nn.gelu,
    "relu": nn.relu,
    "elu": nn.elu,
    "tanh": jnp.tanh,
}
NORMS = ("mixed", "pre", "post")
FFN_OUTS = ("act_ln", "linear")


class MaskedDepthPointwiseConv(nn.Module):
    """DepthPointwiseConv (same parameter tree) with a causal conv mask (H, W, 3, 3); the
    tokens where `skip` (B or 1, H, W, 1) is True bypass the LayerNorm."""

    channels: int
    kernel: tuple = (3, 3)

    @nn.compact
    def __call__(self, x, mask=None, skip=None):
        x = RankDepthwiseConv(kernel_size=tuple(self.kernel), name="Conv_0")(x, mask)
        x = unit_layer_norm(x, skip, name="LayerNorm_0")
        return nn.Conv(
            self.channels,
            (1, 1),
            padding="VALID",
            use_bias=False,
            dtype=DTYPE,
            param_dtype=DTYPE,
            name="Conv_1",
        )(x)


class MaskedConvProjectionBlock(nn.Module):
    channels: int
    n_heads: int = 1
    kernel: tuple = (3, 3)
    ffn_act: str = "swish"
    ffn_factor: int = 2
    ffn_out: str = "act_ln"
    norm: str = "mixed"
    attn_out_proj: bool = False

    @nn.compact
    def __call__(self, x, conv_mask=None, attn_mask=None, skip=None):
        """skip: (B or 1, H, W, 1) bool or None, tokens that bypass every LayerNorm."""
        if self.norm not in NORMS:
            raise ValueError(f"CvT3 norm={self.norm!r}, expected one of {NORMS}")
        if self.ffn_out not in FFN_OUTS:
            raise ValueError(
                f"CvT3 ffn_out={self.ffn_out!r}, expected one of {FFN_OUTS}"
            )
        act = ACTIVATIONS[self.ffn_act]
        x_res = x
        if self.norm == "pre":
            x = unit_layer_norm(x, skip, name="LayerNorm_pre_attn")
        B, H, W, _ = x.shape
        C, nh = self.channels, self.n_heads
        if C % nh:
            raise ValueError("Channels must be divisible by the number of heads")
        dh = C // nh

        def heads(t):
            return t.reshape(B, H * W, nh, dh).transpose(0, 2, 1, 3)

        Q = heads(MaskedDepthPointwiseConv(C, self.kernel)(x, conv_mask, skip))
        K = heads(MaskedDepthPointwiseConv(C, self.kernel)(x, conv_mask, skip))
        V = heads(MaskedDepthPointwiseConv(C, self.kernel)(x, conv_mask, skip))
        att = MaskedSelfAttention()(Q, K, V, attn_mask)  # (B, h, U, dh)
        att = att.transpose(0, 2, 1, 3).reshape(B, H, W, C)
        if self.attn_out_proj:
            att = nn.Dense(C, dtype=DTYPE, param_dtype=DTYPE, name="attn_out_proj")(att)

        if self.norm == "pre":
            x = x_res + att
            x_in = unit_layer_norm(x, skip, name="LayerNorm_pre_ffn")
        else:
            x = unit_layer_norm(x + att, skip)
            x_in = x
        f = x_in.reshape(B, H * W, C)
        f_skip = None if skip is None else skip.reshape(skip.shape[0], H * W, 1)
        if self.ffn_out == "act_ln":
            f = MultiLayerPerceptron(
                layer_widths=(C * self.ffn_factor, C), activation_function=act
            )(f, f_skip)
        else:
            f = MultiLayerPerceptron(
                layer_widths=(C * self.ffn_factor,), activation_function=act
            )(f, f_skip)
            f = nn.Dense(C, dtype=DTYPE, param_dtype=DTYPE, name="ffn_out")(f)
        x = x + f.reshape(B, H, W, C)
        if self.norm == "post":
            x = unit_layer_norm(x, skip, name="LayerNorm_post_ffn")
        return x


class ARCvT3(ARModule):
    n_CP_blocks: tuple = (1, 2)
    channels: tuple = (16, 32)
    attn_heads: tuple = (2, 4)
    kernel: tuple = ((3, 3), (3, 3))
    strides: tuple = ((2, 2), (1, 1))
    ffn_act: str = "swish"
    ffn_factor: int = 2
    ffn_out: str = "act_ln"
    norm: str = "mixed"
    attn_out_proj: bool = False
    global_embed: bool = True  # causal mix of the full earlier tokens (no blind spots)
    start_init: float = 0.02  # std of the first unit's start vector at init (LN: log-derivatives ~ 1/|start|)

    SKIPS_FIRST_UNIT_NORM = True

    def unit_shape(self):
        return tuple(self.strides[0])

    def features(self, x, causal, g):
        if any(tuple(s) != (1, 1) for s in self.strides[1:]):
            raise ValueError(
                "ARCvT3: only the first stage may have stride (the AR unit)"
            )
        B = x.shape[0]
        H, W = self.lattice_size
        Hu, Wu = g.grid
        urank = g.rank.reshape(Hu, Wu)
        site_rank = g.site_rank().reshape(H, W)
        block_kw = dict(
            ffn_act=self.ffn_act,
            ffn_factor=self.ffn_factor,
            ffn_out=self.ffn_out,
            norm=self.norm,
            attn_out_proj=self.attn_out_proj,
        )
        conv_mask = conv_rank_mask(urank, urank, (3, 3)) if causal else None
        first_unit = self.first_unit_mask(g, causal)
        skip = (
            None if first_unit is None else first_unit.reshape(Hu, Wu)[None, :, :, None]
        )
        attn_mask = rank_mask(g.rank, g.rank, strict=False) if causal else None

        h = x.reshape(B, H, W, 1)
        for i in range(len(self.n_CP_blocks)):
            k = tuple(self.kernel[i])
            s = tuple(self.strides[i])
            if causal:
                emb_mask = (
                    conv_rank_mask(site_rank, urank, k, s, strict=True)
                    if i == 0
                    else conv_rank_mask(urank, urank, k, s)
                )
            else:
                emb_mask = None
            h = RankConv(self.channels[i], k, s, name=f"StageBlock_{i}_Conv_0")(
                h, emb_mask
            )
            if i == 0 and self.global_embed:
                # strided local windows leave blind spots under the strict mask (stage-0 kernel 3, stride 2: the
                # corner spin of every token lies only in its own token's window; kernel 5 fixes raster but not
                # every order): add a causal mix of the full earlier tokens, as ARViT2D's "mix" embedding
                # (circulant in the unmasked pass, so the full pass stays equivariant)
                tok = x.reshape(B, -1)[:, g.sites]  # (B, U, m)
                e = nn.Dense(
                    self.channels[0],
                    dtype=DTYPE,
                    param_dtype=DTYPE,
                    name="global_embed_Dense",
                )(tok)
                strict = rank_mask(g.rank, g.rank, strict=True) if causal else None
                h = h + MaskedAffinity(g.grid, name="global_embed")(e, strict).reshape(
                    h.shape
                )
            if i == 0 and causal:
                # the first unit sees no spin under the strict mask: without a learned start its features are
                # the zero-init biases, and every LayerNorm of that zero-variance vector multiplies the gradient
                # by 1/sqrt(eps) (|J| ~ 1e40 after the stack, VMC stuck at the uniform state)
                start = self.first_unit_start(
                    self.param(
                        "start",
                        nn.initializers.normal(self.start_init),
                        (self.channels[0],),
                        DTYPE,
                    )
                )
                first = jnp.asarray((urank == 0)[None, :, :, None], DTYPE)
                h = h + first * start
            for j in range(self.n_CP_blocks[i]):
                if self.norm == "mixed":
                    h = unit_layer_norm(h, skip, name=f"StageBlock_{i}_LN_{j}")
                h = MaskedConvProjectionBlock(
                    channels=self.channels[i],
                    n_heads=self.attn_heads[i],
                    kernel=(3, 3),
                    name=f"StageBlock_{i}_CP_{j}",
                    **block_kw,
                )(h, conv_mask, attn_mask, skip)
            h = unit_layer_norm(h, skip, name=f"StageBlock_{i}_LN_out")
        return h.reshape(B, Hu * Wu, -1)
