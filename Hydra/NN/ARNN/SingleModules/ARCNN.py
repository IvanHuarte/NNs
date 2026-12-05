"""
Autoregressive CNN: Hydra.NN.NN.CNN's circular conv blocks with rank masks.

    layer 0    conv spins -> units (stride = unit), STRICT mask: unit p reads
               only spins of units with rank < rank p (PixelCNN "mask A", but
               for any ordering and across the periodic boundary)
    layer i    conv units -> units, inclusive mask ("mask B")
    each layer conv -> [+ causal global pool] -> LayerNorm -> activation

Stacked local masked convolutions have blind spots (with a raster order and
a 3x3 kernel, the receptive field of a site never reaches the rest of the row
above, to its right). causal_pool adds to every layer a dense map of the mean
of the features of all the earlier units (inclusive mask), which closes them
at the cost of one (U, U) masked average per layer.
"""

import flax.linen as nn
import jax.numpy as jnp

from ..base import ARModule
from ..layers import CausalMeanPool, MaskedAffinity, RankConv
from ..ordering import conv_rank_mask, rank_mask

DTYPE = jnp.float64

ACTIVATIONS = {"swish": nn.swish, "gelu": nn.gelu, "relu": nn.relu, "tanh": jnp.tanh}


class ARCNN(ARModule):
    channels: tuple = (16, 16, 16)
    kernel: tuple = (3, 3)
    unit: tuple = (1, 1)
    causal_pool: bool = True
    global_embed: bool = (
        True  # causal mix of the full earlier units (no blind spots, see ARCvT3)
    )
    start_init: float = (
        0.02  # std of the first unit's start vector at init (see ARCvT3)
    )
    activation: str = "swish"

    def unit_shape(self):
        return tuple(self.unit)

    def features(self, x, causal, g):
        B = x.shape[0]
        H, W = self.lattice_size
        Hu, Wu = g.grid
        urank = g.rank.reshape(Hu, Wu)
        site_rank = g.site_rank().reshape(H, W)
        act = ACTIVATIONS[self.activation]
        k = tuple(self.kernel)
        pool_mask = rank_mask(g.rank, g.rank, strict=False) if causal else None

        h = x.reshape(B, H, W, 1)
        for i, C in enumerate(self.channels):
            s = tuple(self.unit) if i == 0 else (1, 1)
            if causal:
                mask = (
                    conv_rank_mask(site_rank, urank, k, s, strict=True)
                    if i == 0
                    else conv_rank_mask(urank, urank, k, s)
                )
            else:
                mask = None
            h = RankConv(C, k, s, name=f"ConvBlock_{i}_Conv_0")(h, mask)
            if (
                i == 0 and self.global_embed
            ):  # causal mix of the full earlier units, as in ARCvT3
                tok = x.reshape(B, -1)[:, g.sites]
                e = nn.Dense(
                    C, dtype=DTYPE, param_dtype=DTYPE, name="global_embed_Dense"
                )(tok)
                strict = rank_mask(g.rank, g.rank, strict=True) if causal else None
                h = h + MaskedAffinity(g.grid, name="global_embed")(e, strict).reshape(
                    h.shape
                )
            if (
                i == 0 and causal
            ):  # learned start for the first unit (it sees no spin): see ARCvT3
                start = self.first_unit_start(
                    self.param(
                        "start", nn.initializers.normal(self.start_init), (C,), DTYPE
                    )
                )
                h = h + jnp.asarray((urank == 0)[None, :, :, None], DTYPE) * start
            if self.causal_pool:
                p = CausalMeanPool(C, name=f"ConvBlock_{i}_pool")(
                    h.reshape(B, Hu * Wu, C), pool_mask
                )
                h = h + p.reshape(B, Hu, Wu, C)
            h = act(
                nn.LayerNorm(
                    dtype=DTYPE, param_dtype=DTYPE, name=f"ConvBlock_{i}_LayerNorm_0"
                )(h)
            )
        return h.reshape(B, Hu * Wu, -1)
