"""
Autoregressive ViT2D: the factored-attention ViT of Hydra.NN.NN.ViT2D with a
causal mask over its tokens.

The AR unit is the token (ty x tx patch, K = 2^(ty tx) outcomes): the network
gives the joint distribution of the spins of a patch given the earlier patches
("patched" autoregression), so a 6x6 lattice with 2x2 tokens is sampled in 9
steps. Token (1, 1) is the site-by-site model.

Attention is ViT2D's positional (factored) attention, an input-independent
circulant weight alpha(q - p) per head, masked with the token ranks:

    y_p = sum_{q : rank q <= rank p} alpha(q - p) V x_q

Causal embedding (the residual stream of token p must never carry its own
spins), `embed`:
    "mix"    h_p = start + sum_{q : rank q < rank p} alpha_0(q - p) E x_q
             (a strict masked circulant mixing of the token embeddings)
    "shift"  h_p = E x_{prev(p)}, start for the first token (the decoder
             "shift right" of language models, prev = previous in the order)
Blocks are ViT2D's (pre-norm attention + MLP, residuals) with inclusive masks.

Unmasked (phase "full"), the same weights give a token-translation
equivariant network (with "shift" it is exactly ViT2D's architecture), whose
pooled output gives a phase of the whole configuration.
"""

import flax.linen as nn
import jax.numpy as jnp

from ...toolbox import MultiLayerPerceptron
from ..base import ARModule
from ..layers import MaskedAffinity, MaskedPositionalAttention
from ..ordering import rank_mask

DTYPE = jnp.float64

EMBEDS = ("mix", "shift")


class MaskedViT2DBlock(nn.Module):
    """ViT2DBlock (same parameter tree) with a causal token mask (U, U) or None."""

    grid: tuple
    n_heads: int
    n_ffn_layers: int

    @nn.compact
    def __call__(self, x, mask=None):
        d = x.shape[-1]
        if d % self.n_heads:
            raise ValueError("The number of heads must divide the embedding dimensions")
        sa = MaskedPositionalAttention(
            self.grid, self.n_heads, d // self.n_heads, name="MultiHeadPositionalAttention_0"
        )
        x = x + sa(nn.LayerNorm(dtype=DTYPE, param_dtype=DTYPE, name="LayerNorm_0")(x), mask)
        ffn = MultiLayerPerceptron([d] * self.n_ffn_layers, name="MultiLayerPerceptron_0")
        return ffn(x) + x


class ARViT2D(ARModule):
    token_size: tuple = (2, 2)
    embedding_d: int = 32
    n_heads: int = 4
    n_blocks: int = 2
    n_ffn_layers: int = 1
    embed: str = "mix"

    def unit_shape(self):
        return tuple(self.token_size)

    def features(self, x, causal, g):
        if self.embed not in EMBEDS:
            raise ValueError(f"embed={self.embed!r}, expected one of {EMBEDS}")
        B = x.shape[0]
        tok = x.reshape(B, -1)[:, g.sites]  # (B, U, m), patch order
        e = nn.Dense(self.embedding_d, dtype=DTYPE, param_dtype=DTYPE, name="Dense_0")(tok)
        start = self.param("start", nn.initializers.normal(0.02), (self.embedding_d,), DTYPE)

        if self.embed == "mix":
            strict = rank_mask(g.rank, g.rank, strict=True) if causal else None
            h = MaskedAffinity(g.grid, name="causal_embed")(e, strict) + start
        elif causal:
            prev = g.order[g.rank - 1]  # previous unit in the order (garbage for the first)
            first = (g.rank == 0)[None, :, None]
            h = jnp.where(first, start, e[:, prev, :])
        else:
            h = e

        incl = rank_mask(g.rank, g.rank, strict=False) if causal else None
        for i in range(self.n_blocks):
            h = MaskedViT2DBlock(
                g.grid, self.n_heads, self.n_ffn_layers, name=f"ViT2DBlock_{i}"
            )(h, incl)
        return h
