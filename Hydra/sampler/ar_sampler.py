"""
Exact sampler of Hydra's autoregressive networks (Hydra.NN.ARNN).

Differences with NetKet's ARDirectSampler:
    - one network pass per unit (unit_conditional): a token of m spins is
      drawn at once from its K = 2^m joint conditional (6x6 with 2x2 tokens:
      9 passes instead of 36);
    - it accepts a Hilbert space with a total Sz constraint: the AR modules
      restrict their conditionals to the sector, so every sample belongs to
      it (NetKet's sampler refuses constrained spaces);
    - at the end it applies postprocess_samples, the random group element of
      the mixture symmetrization wrappers (Hydra.NN.ARNN.Symm);
    - rejection=True: amplitude-projected states (ARSymm phase_mode
      "amplitude") are sampled exactly by rejection, drawing candidates from
      the mixture q and accepting each with probability |psi|^2 / q
      (model.log_acceptance) until the batch is full. The sampler state keeps
      the acceptance of the last batch (state.acceptance): it is
      sum_s |psi_P(s)|^2, small for unsymmetric (e.g. random) states;
    - chunk_size (config0 sampler "chunk_sampler"): the network passes inside
      the sampler are chunked over the samples (the rejection step evaluates
      |G| images per candidate).

The model methods are called by name with keyword arguments, so this also
works with the mixed-precision apply function of Hydra.NN.precision.
Samples are independent: no thermalization, no autocorrelation.
"""

from functools import partial

import flax
import jax
from jax import numpy as jnp
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from netket import config
from netket import jax as nkjax
from netket.sampler import ARDirectSampler, Sampler, SamplerState
from netket.utils import struct
from netket.utils.types import PRNGKeyT


class ARSamplerState(SamplerState):
    key: PRNGKeyT
    """state of the random number generator."""
    n_drawn: jnp.ndarray
    """candidates drawn in the last batch (= samples without rejection)."""
    n_accepted: jnp.ndarray
    """candidates accepted in the last batch."""

    def __init__(self, key, n_drawn=None, n_accepted=None):
        self.key = key
        self.n_drawn = jnp.zeros((), jnp.float64) if n_drawn is None else n_drawn
        self.n_accepted = (
            jnp.zeros((), jnp.float64) if n_accepted is None else n_accepted
        )
        super().__init__()

    @property
    def acceptance(self):
        """Acceptance of the rejection step in the last batch (1 without rejection)."""
        return (
            float(self.n_accepted / jnp.maximum(self.n_drawn, 1.0))
            if self.n_drawn
            else 1.0
        )


class ARSampler(ARDirectSampler):
    rejection: bool = struct.field(pytree_node=False, default=False)
    chunk_size: int | None = struct.field(pytree_node=False, default=None)

    def __init__(self, hilbert, dtype=None, rejection=False, chunk_size=None):
        Sampler.__init__(self, hilbert, machine_pow=2, dtype=dtype)
        self.machine_pow = float(self.machine_pow)
        self.rejection = bool(rejection)
        self.chunk_size = chunk_size

    def _init_state(self, model, variables, key):
        return ARSamplerState(key=key)

    def _apply(self, model, variables, x, method, **kw):
        """model.<method>(x, **kw), chunked over the samples."""
        f = lambda y: model.apply(variables, y, method=method, **kw)  # noqa: E731
        if self.chunk_size is None or self.chunk_size >= x.shape[0]:
            return f(x)
        return nkjax.apply_chunked(f, chunk_size=self.chunk_size)(x)

    @partial(
        jax.jit, static_argnames=("model", "chain_length", "return_log_probabilities")
    )
    def _sample_chain(
        self, model, variables, state, chain_length, return_log_probabilities=False
    ):
        if "cache" in variables:
            variables, _ = flax.core.pop(variables, "cache")
        new_key, key_draw = jax.random.split(state.key)
        n = self.n_batches * chain_length

        def draw(key):
            """n independent samples of the mixture q (AR + random group element)."""
            key_scan, key_post = jax.random.split(key)
            σ = jnp.zeros((n, self.hilbert.size), dtype=self.dtype)
            if config.netket_sharding:
                σ = jax.lax.with_sharding_constraint(
                    σ, NamedSharding(jax.sharding.get_abstract_mesh(), P("S"))
                )
            order, sites, bits = model.apply(variables, σ, method="unit_layout")
            local_states = jnp.asarray(self.hilbert.local_states, dtype=self.dtype)
            unit_spins = local_states[bits]  # (K, m)
            outcomes = jnp.arange(bits.shape[0])

            def step(carry, u):
                σ, key, log_prob = carry
                key, sub = jax.random.split(key)
                p = self._apply(
                    model, variables, σ, "unit_conditional", index=u
                )  # (n, K)
                o, po = nkjax.batch_choice(sub, outcomes, p, return_prob=True)
                σ = σ.at[:, sites[u]].set(unit_spins[o])
                return (σ, key, log_prob + jnp.log(po)), None

            (σ, _, log_prob), _ = jax.lax.scan(
                step, (σ, key_scan, jnp.zeros((n,))), order
            )
            σ = model.apply(variables, σ, key=key_post, method="postprocess_samples")
            return σ, log_prob

        n_drawn = n_accepted = jnp.asarray(float(n))

        if not self.rejection:
            σ, log_prob = draw(key_draw)
        else:

            def body(carry):
                buf, lbuf, filled, key, drawn, accepted = carry
                key, k_draw, k_acc = jax.random.split(key, 3)
                cand, lc = draw(k_draw)
                la = self._apply(model, variables, cand, "log_acceptance")
                acc = jnp.log(jax.random.uniform(k_acc, (n,))) < la
                pos = filled + jnp.cumsum(acc) - 1
                pos = jnp.where(acc & (pos < n), pos, n)  # n: dropped
                buf = buf.at[pos].set(cand, mode="drop")
                lbuf = lbuf.at[pos].set(lc, mode="drop")
                filled = jnp.minimum(filled + acc.sum().astype(filled.dtype), n).astype(
                    filled.dtype
                )
                return buf, lbuf, filled, key, drawn + n, accepted + acc.sum()

            buf = jnp.zeros((n, self.hilbert.size), dtype=self.dtype)
            zero = jnp.zeros((), jnp.float64)
            init = (
                buf,
                jnp.zeros((n,)),
                jnp.zeros((), jnp.int32),
                key_draw,
                zero,
                zero,
            )
            σ, log_prob, _, _, n_drawn, n_accepted = jax.lax.while_loop(
                lambda c: c[2] < n, body, init
            )

        σ = σ.reshape((self.n_batches, chain_length, self.hilbert.size))
        new_state = state.replace(key=new_key, n_drawn=n_drawn, n_accepted=n_accepted)
        if return_log_probabilities:
            # log probability of the AR draw (before the random group element)
            return (σ, log_prob.reshape((self.n_batches, chain_length))), new_state
        return σ, new_state
