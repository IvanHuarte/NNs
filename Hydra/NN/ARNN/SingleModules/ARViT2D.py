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
             (a strict masked circulant mixing of the token embeddings;
             start_mode "all": start on every token, "first": on the first
             unit of the causal pass only, as ARCvT3)
    "shift"  h_p = E x_{prev(p)}, start for the first token (the decoder
             "shift right" of language models, prev = previous in the order)
Blocks are ViT2D's (pre-norm attention + MLP, residuals) with inclusive masks.

The first unit sees no spin, so the first LayerNorm of its residual stream
normalizes the learned start vector alone, and the log-derivatives through it
scale as 1/|start|. With a small start (start_init 0.02, |start| ~ 0.1) those
few directions dominate the QGT (diagonal 1e1-1e3 against ~1e-2 for the rest of
the network) and SR, which barely moves stiff directions, keeps |start| small.
start_init ~ 1 keeps them O(1); use it with start_mode "first", so that a large
start does not swamp the embeddings of the other tokens. first_unit_norm=False
removes the scale invariance instead: the first unit's stream skips every
LayerNorm (the blocks' and the head's).

Unmasked (phase "full"), the same weights give a token-translation
equivariant network (with "shift" it is exactly ViT2D's architecture), whose
pooled output gives a phase of the whole configuration.
"""

import flax.linen as nn
import jax.numpy as jnp

from ...toolbox import MultiLayerPerceptron
from ..base import ARModule, unit_layer_norm
from ..layers import MaskedAffinity, MaskedPositionalAttention
from ..ordering import rank_mask

DTYPE = jnp.float64

EMBEDS = ("mix", "shift")


class MaskedViT2DBlock(nn.Module):
    """ViT2DBlock (same parameter tree) with a causal token mask (U, U) or None; the tokens
    where `skip` (B or 1, U, 1) is True bypass the LayerNorm."""

    grid: tuple
    n_heads: int
    n_ffn_layers: int

    @nn.compact
    def __call__(self, x, mask=None, skip=None):
        d = x.shape[-1]
        if d % self.n_heads:
            raise ValueError("The number of heads must divide the embedding dimensions")
        sa = MaskedPositionalAttention(
            self.grid,
            self.n_heads,
            d // self.n_heads,
            name="MultiHeadPositionalAttention_0",
        )
        x = x + sa(unit_layer_norm(x, skip, name="LayerNorm_0"), mask)
        ffn = MultiLayerPerceptron(
            [d] * self.n_ffn_layers, name="MultiLayerPerceptron_0"
        )
        return ffn(x, skip) + x


class ARViT2D(ARModule):
    token_size: tuple = (2, 2)
    embedding_d: int = 32
    n_heads: int = 4
    n_blocks: int = 2
    n_ffn_layers: int = 1
    embed: str = "mix"
    start_init: float = (
        0.02  # std of the start vector at init (see the module docstring)
    )
    start_mode: str = "all"  # "mix" embedding: start on every token ("all") or on the first unit ("first")

    SKIPS_FIRST_UNIT_NORM = True

    def unit_shape(self):
        return tuple(self.token_size)

    def features(self, x, causal, g):
        if self.embed not in EMBEDS:
            raise ValueError(f"embed={self.embed!r}, expected one of {EMBEDS}")
        B = x.shape[0]
        tok = x.reshape(B, -1)[:, g.sites]  # (B, U, m), patch order
        e = nn.Dense(self.embedding_d, dtype=DTYPE, param_dtype=DTYPE, name="Dense_0")(
            tok
        )
        start = self.first_unit_start(
            self.param(
                "start",
                nn.initializers.normal(self.start_init),
                (self.embedding_d,),
                DTYPE,
            )
        )

        if self.embed == "mix":
            if self.start_mode not in ("all", "first"):
                raise ValueError(
                    f"start_mode={self.start_mode!r}, expected 'all' or 'first'"
                )
            strict = rank_mask(g.rank, g.rank, strict=True) if causal else None
            h = MaskedAffinity(g.grid, name="causal_embed")(e, strict)
            if self.start_mode == "all":
                h = h + start
            elif (
                causal
            ):  # "first": the unmasked pass stays token-translation equivariant
                h = h + jnp.asarray((g.rank == 0)[None, :, None], DTYPE) * start
        elif causal:
            prev = g.order[
                g.rank - 1
            ]  # previous unit in the order (garbage for the first)
            first = (g.rank == 0)[None, :, None]
            h = jnp.where(first, start, e[:, prev, :])
        else:
            h = e

        incl = rank_mask(g.rank, g.rank, strict=False) if causal else None
        first = self.first_unit_mask(g, causal)
        skip = None if first is None else first[None, :, None]
        for i in range(self.n_blocks):
            h = MaskedViT2DBlock(
                g.grid, self.n_heads, self.n_ffn_layers, name=f"ViT2DBlock_{i}"
            )(h, incl, skip)
        return h
