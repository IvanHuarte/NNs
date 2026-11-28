"""
ARSplit: autoregressive modulus + phase from any (non-autoregressive) network.

    log psi(x) = log psi_AR(x) + i phi(x)

The modulus (and the sampling) comes from the AR branch "Modulus" (an AR
single module, or an AR flux/symmetry tree); the phase phi from the branch
"Phase", any Hydra.NN.NN tree evaluated on the whole configuration
(B, H, W, 1), e.g. Sequivariant(ViT2D, OutputHead): the phase needs no
normalization, so it keeps the full expressivity and equivariance of the
non-autoregressive networks. A complex Phase output contributes its
imaginary part, a real one is the phase itself. The own phase of the AR
branch (if any) is kept.
"""

import flax.linen as nn
import jax.numpy as jnp


class ARSplit(nn.Module):
    Modulus: nn.Module
    Phase: nn.Module
    lattice_size: tuple = None

    def _lattice(self):
        size = self.lattice_size or getattr(self.Modulus, "lattice_size", None)
        if size is None:
            raise ValueError("ARSplit needs lattice_size")
        return tuple(size)

    def __call__(self, x):
        H, W = self._lattice()
        x = jnp.atleast_2d(x).reshape(-1, H * W)
        log_psi = self.Modulus(x)
        phi = jnp.atleast_1d(self.Phase(x.reshape(-1, H, W, 1)))
        phi = phi.reshape(x.shape[0], -1)[:, 0]
        if jnp.iscomplexobj(phi):
            phi = phi.imag
        return log_psi + 1j * phi.astype(jnp.float64)

    # --- AR interface: everything about the distribution comes from Modulus
    def log_unit_probs(self, x):
        return self.Modulus.log_unit_probs(x)

    def log_mixture(self, x):
        return self.Modulus.log_mixture(x)

    def log_abs2(self, x):
        """|psi|^2 comes from the AR branch only: the phase network is not evaluated."""
        return self.Modulus.log_abs2(x)

    def unit_conditional(self, x, index):
        return self.Modulus.unit_conditional(x, index)

    def conditionals_log_psi(self, x):
        return self.Modulus.conditionals_log_psi(x)

    def unit_layout(self):
        return self.Modulus.unit_layout()

    def site_order(self):
        return self.Modulus.site_order()

    def postprocess_samples(self, x, key):
        return self.Modulus.postprocess_samples(x, key)
