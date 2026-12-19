import flax.linen as nn
import jax.numpy as jnp

from Hydra.NN.toolbox import MarshallSign


class Marshall(nn.Module):
    """
    Marshall sign rule as a fixed prior on the phase of any network,

        psi(x) = M(x) psi_wrapped(x),   M(x) = (-1)^(N_up on one sublattice)

    (Hydra.NN.toolbox.MarshallSign), exact for the unfrustrated Heisenberg
    model; for J1-J2 the network learns the correction. On an L x L torus with
    L even and S^z = 0, M commutes with the translations and the spin flip
    (both change it by (-1)^(N/2), N/2 even), so its place among those
    wrappers does not matter. Needs the configuration as a grid (B, L, L, C).
    """

    MarshallWrap: nn.Module

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        log_psi = self.MarshallWrap(x)
        phase = MarshallSign(lattice_size=x.shape[1:3], radians=True)(x)
        return log_psi + 1j * phase.reshape((-1,) + (1,) * (log_psi.ndim - 1))
