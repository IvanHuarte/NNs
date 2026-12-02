import flax.linen as nn
import jax.numpy as jnp
import netket as nk


class ARNNWrapper(nk.models.AbstractARNN):
    """
    Top wrapper of the autoregressive networks (the AR counterpart of
    NNWrapper). It reshapes the inputs to the flat (B, N) configuration and
    exposes the AR interface of the wrapped tree to the samplers:

        conditional(x, index)        per-site probabilities (NetKet's
                                     ARDirectSampler), sites visited in the
                                     order given by reorder
        unit_layout(), unit_conditional(x, index), postprocess_samples(x, key)
                                     per-unit sampling and the random group
                                     element of the symmetrization wrappers
                                     (Hydra's ARSampler)

    Modules without the unit interface (e.g. ARViT) are sampled site by site
    in the natural order.
    """

    ARNN: nn.Module
    hilbert: nk.hilbert
    lattice_size: tuple[int, int]
    machine_pow: int = 2

    def setup(self):
        self.ARNN_model = self.ARNN

    def _has(self, name):
        return hasattr(type(self.ARNN), name)

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        # Autoregressive models work on the flattened (B, N) configuration.
        # Accepts (N,), (B, N) or (B, Lx, Ly, 1).
        x = x.reshape(-1, self.hilbert.size)

        x = self.ARNN_model(x)

        return jnp.atleast_1d(jnp.squeeze(x))

    def conditionals_log_psi(self, inputs):
        return self.ARNN_model.conditionals_log_psi(
            inputs.reshape(-1, self.hilbert.size)
        )

    def conditional(self, inputs: jnp.ndarray, index: int) -> jnp.ndarray:
        # Same as NetKet's AbstractARNN.conditional, redefined so that
        # ARDirectSampler does not depend on the installed NetKet version.
        return self.conditionals(inputs)[:, index, :]

    def _site_order(self):
        if self._has("site_order"):
            return self.ARNN_model.site_order()
        return jnp.arange(self.hilbert.size)

    def reorder(self, inputs, axis=0):
        return jnp.take(inputs, self._site_order(), axis=axis)

    def inverse_reorder(self, inputs, axis=0):
        return jnp.take(inputs, jnp.argsort(self._site_order()), axis=axis)

    def unit_layout(self, x=None):
        # x is unused: samplers pass a positional input so that this also goes
        # through apply functions that expect one (mixed precision)
        if self._has("unit_layout"):
            return self.ARNN_model.unit_layout()
        N = self.hilbert.size
        return jnp.arange(N), jnp.arange(N)[:, None], jnp.array([[0], [1]])

    def unit_conditional(self, inputs, index):
        if self._has("unit_conditional"):
            return self.ARNN_model.unit_conditional(
                inputs.reshape(-1, self.hilbert.size), index
            )
        return self.conditional(inputs, index)

    def postprocess_samples(self, x, key):
        if self._has("postprocess_samples"):
            return self.ARNN_model.postprocess_samples(x, key)
        return x

    def log_acceptance(self, x):
        """log(|psi|^2 / q) of the samples drawn from q (0 = always accepted)."""
        x = x.reshape(-1, self.hilbert.size)
        if self._has("log_acceptance"):
            return self.ARNN_model.log_acceptance(x)
        return jnp.zeros(x.shape[0])
