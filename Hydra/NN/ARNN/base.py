"""
Base class of the autoregressive single modules (Hydra.NN.ARNN.SingleModules).

A subclass only writes the backbone,

    features(x, causal, g) -> (B, U, d)

one feature vector per unit (spin or token) of the UnitGrid g, from spins x
(B, H, W) in {+1, -1} (0 = not sampled yet). With causal=True every feature of
unit u may only depend on the units that precede u in the order (rank masks,
see ordering.py); with causal=False the same layers run unmasked (the
equivariant network of Hydra.NN.NN), which is only used for the "full" phase.

The base class adds
    - the per-unit head: K = 2^m logits (joint distribution of the m spins
      of the unit) and, optionally, K conditional phases;
    - the normalization of the conditionals, restricted to the total Sz
      sector of a constrained Hilbert space (the AR state then has exactly
      norm 1 inside the sector and never samples outside it);
    - log psi = 1/2 sum_u log p(u | <u) + i phase, with
        phase = "none"          real positive amplitude (the modulus only)
                "conditional"   sum_u phi_u(u | <u), from the causal pass
                "full"          sum_u arg(z_u), z_u = a_u + i b_u from the
                                unmasked pass: every unit adds a phase that
                                depends on the whole configuration (a product
                                of local signs, e.g. Marshall-like, is a sum of
                                per-unit phases), invariant under the
                                translations of the backbone
                "full_pooled"   arg(sum_u chi_k(u) z_u) (momentum k = irrep on
                                the unit grid)
                "both"          conditional + full
      No causal constraint is needed for the phase: "full" phases keep the
      equivariance of the unmasked backbone.
    - the per-site conditionals NetKet's ARDirectSampler asks for, and the
      per-unit ones used by Hydra's ARSampler (one network pass per unit).
    - normalize=False drops the softmax: log psi = 1/2 sum_u logit(u | <u)
      + i phase, the same causal network as an unnormalized ansatz (no exact
      sampling: use an MCMC sampler). It separates the causal architecture
      from the normalization of the conditionals.
    - first_unit_norm=False: the stream of the first unit (it sees no spin, so
      it holds only the learned start vector) passes every LayerNorm of the
      causal pass unnormalized, here and in the backbone. A LayerNorm of a
      vector that depends on start alone is invariant to the scale of start,
      so d log psi / d start ~ 1/|start| and a small start dominates the QGT.
      Only the backbones with SKIPS_FIRST_UNIT_NORM support it.
    - first_unit_table=True: the conditionals of the first unit (and its
      conditional phases) are free parameters (first_unit_logits,
      first_unit_phase: K values each) instead of the network's output on the
      start vector, and start is frozen (no gradient). No direction of the QGT
      then goes through a LayerNorm of start alone; start (fixed at its init,
      use start_init ~ 1) is only the context the later units see.
    - freeze_start=True: start is frozen (no gradient) and the network still
      gives the first unit's conditionals: the control of first_unit_table
      that removes the start directions from the QGT without the free table.

All the fields have defaults (flax dataclasses are not keyword-only).
"""

import functools
from typing import Any

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
from netket.hilbert.constraint import SumConstraint

from .layers import NEG
from .ordering import ORDERS, UnitGrid

DTYPE = jnp.float64

FLOOR = -1e4  # log p of forbidden outcomes: exp(2 FLOOR) = 0 also in float32
PHASES = ("none", "conditional", "full", "full_pooled", "both")
FULL_PHASES = ("full", "full_pooled", "both")


def unit_layer_norm(x, skip=None, name=None):
    """nn.LayerNorm over the last axis (created in the calling module); where the boolean
    `skip` (broadcastable to x[..., :1]) is True the vector passes unchanged."""
    y = nn.LayerNorm(dtype=DTYPE, param_dtype=DTYPE, name=name)(x)
    return y if skip is None else jnp.where(skip, x, y)


@functools.lru_cache(maxsize=None)
def unit_grid(lattice_size, unit, order):
    return UnitGrid(lattice_size, unit, order)


def sector_counts(hilbert, N):
    """(n_up, n_down) fixed by the total Sz constraint of a spin-1/2 space, else None."""
    if hilbert is None or not getattr(hilbert, "constrained", False):
        return None
    c = hilbert.constraint
    if not isinstance(c, SumConstraint) or not np.allclose(
        np.asarray(hilbert.local_states), [1, -1]
    ):
        raise ValueError(
            f"AR modules only support spin-1/2 with a total Sz constraint, got {hilbert}"
        )
    s = int(round(float(c.sum_value)))
    if (N + s) % 2:
        raise ValueError(f"sum constraint {s} impossible with {N} spins")
    n_up = (N + s) // 2
    return n_up, N - n_up


class ARModule(nn.Module):
    """Base of the AR single modules: see the module docstring."""

    hilbert: Any = None
    lattice_size: tuple = None
    order: str = "raster"
    phase: str = "conditional"
    irrep: tuple = (0, 0)  # momentum (n_y, n_x) of the "full" phase, k = 2 pi n / L
    head_layers: int = 1
    normalize: bool = True  # False: unnormalized causal ansatz, MCMC sampling only
    first_unit_norm: bool = (
        True  # False: the first unit skips the LayerNorms (module docstring)
    )

    first_unit_table: bool = (
        False  # True: free first-unit conditionals, frozen start (module docstring)
    )

    freeze_start: bool = False  # True: start gets no gradient (module docstring)

    SKIPS_FIRST_UNIT_NORM = (
        False  # backbones that honour first_unit_norm=False set it to True
    )

    # ---------------------------------------------------------------- layout
    def unit_shape(self):
        """Spins per unit (ty, tx); subclasses with tokens override it."""
        return (1, 1)

    def grid(self):
        if self.lattice_size is None:
            raise ValueError(f"{type(self).__name__} needs lattice_size")
        if self.order not in ORDERS:
            raise ValueError(f"order={self.order!r}, expected one of {ORDERS}")
        return unit_grid(
            tuple(int(v) for v in self.lattice_size),
            tuple(int(v) for v in self.unit_shape()),
            self.order,
        )

    def _flat(self, x):
        N = int(np.prod(self.lattice_size))
        x = jnp.atleast_2d(x)
        return x.reshape(x.shape[0], N)

    def unit_layout(self):
        """(order (U,), sites (U, m), bits (K, m)) as int32 arrays (for samplers)."""
        g = self.grid()
        return jnp.asarray(g.order), jnp.asarray(g.sites), jnp.asarray(g.bits)

    def site_order(self):
        return jnp.asarray(self.grid().site_order)

    def postprocess_samples(self, x, key):
        """Identity: symmetrization wrappers apply a random group element here."""
        return x

    # ------------------------------------------------------------- backbone
    def features(self, x, causal, g):  # pragma: no cover (abstract)
        raise NotImplementedError

    def first_unit_mask(self, g, causal):
        """(U,) bool, True on the first unit when its LayerNorms are skipped; None otherwise."""
        if self.first_unit_norm or not causal:
            return None
        if not self.SKIPS_FIRST_UNIT_NORM:
            raise ValueError(
                f"{type(self).__name__} does not support first_unit_norm=False"
            )
        return np.asarray(g.rank) == 0

    def first_unit_start(self, start):
        """The learned start vector as the backbone uses it: frozen with freeze_start or first_unit_table."""
        is_frozen = self.freeze_start or self.first_unit_table
        return jax.lax.stop_gradient(start) if is_frozen else start

    def _first_unit_override(self, values, g, name, init):
        """values (B, U, K) with the first unit's row replaced by the free parameters `name` (K,)."""
        table = self.param(name, init, (g.K,), DTYPE)
        first = jnp.asarray(np.asarray(g.rank) == 0)[None, :, None]
        return jnp.where(first, table[None, None, :], values)

    def _unit_head(self, f, K, name, kernel_init, first=None):
        h = unit_layer_norm(f, first, name=f"{name}_norm")
        for i in range(self.head_layers):
            h = nn.gelu(
                nn.Dense(
                    f.shape[-1], dtype=DTYPE, param_dtype=DTYPE, name=f"{name}_{i}"
                )(h)
            )
        return nn.Dense(
            K,
            dtype=DTYPE,
            param_dtype=DTYPE,
            kernel_init=kernel_init,
            name=f"{name}_out",
        )(h)

    @nn.compact
    def _forward(self, x, causal=True):
        """
        causal: (logits (B, U, K), conditional phases (B, U, K) or None)
        full:   phase (B,), see the module docstring
        """
        if self.phase not in PHASES:
            raise ValueError(f"phase={self.phase!r}, expected one of {PHASES}")
        g = self.grid()
        f = self.features(x, causal, g)  # (B, U, d)
        if causal:
            first = self.first_unit_mask(g, causal)
            if first is not None:
                first = first[None, :, None]
            logits = self._unit_head(f, g.K, "logits", nn.initializers.zeros, first)
            cph = None
            if self.phase in ("conditional", "both"):
                cph = self._unit_head(
                    f, g.K, "cond_phase", nn.initializers.normal(0.01), first
                )
            if self.first_unit_table:
                logits = self._first_unit_override(
                    logits, g, "first_unit_logits", nn.initializers.zeros
                )
                if cph is not None:
                    cph = self._first_unit_override(
                        cph, g, "first_unit_phase", nn.initializers.normal(0.01)
                    )
            return logits, cph
        ab = self._unit_head(
            f, 2, "full_phase", nn.initializers.normal(0.01)
        )  # (B, U, 2)
        z = (ab[..., 0] + 1j * ab[..., 1]).astype(jnp.complex128)
        if self.phase != "full_pooled":
            return jnp.angle(z + 1e-30).sum(axis=1)
        H, W = self.lattice_size
        ty, tx = g.unit
        r, c = np.divmod(np.arange(g.U), g.grid[1])
        ang = 2 * np.pi * (self.irrep[0] * r * ty / H + self.irrep[1] * c * tx / W)
        return jnp.angle(jnp.sum(z * jnp.exp(1j * ang)[None], axis=1) + 1e-30)

    # -------------------------------------------------------- distributions
    def _outcomes(self, x, g):
        """(B, U) outcome index of every unit (local index 0 = +1, big-endian)."""
        l = (x[:, g.sites] < 0).astype(jnp.int32)  # (B, U, m)
        w = jnp.asarray(2 ** (g.m - 1 - np.arange(g.m)), jnp.int32)
        return (l * w).sum(-1)

    def _allowed(self, x, g):
        """(B, U, K) outcomes compatible with the Sz sector given the earlier units."""
        N = x.shape[1]
        counts = sector_counts(self.hilbert, N)
        if counts is None:
            return None
        n_up, n_dn = counts
        up = (x[:, g.sites] > 0).sum(-1)  # (B, U); unsampled spins (0) do not count
        up_o = up[:, g.order]
        c_up = (jnp.cumsum(up_o, axis=1) - up_o)[:, g.rank]  # ups before each unit
        n_before = jnp.asarray(g.rank * g.m)[None, :, None]
        o_up = jnp.asarray((g.bits == 0).sum(1))[None, None, :]
        c_up = c_up[..., None]
        return (c_up + o_up <= n_up) & (n_before - c_up + (g.m - o_up) <= n_dn)

    def _unit_logits(self, x):
        """Unit logits (B, U, K) from the causal pass, the conditional phases (or None) and the Sz mask."""
        g = self.grid()
        x = self._flat(x)
        H, W = self.lattice_size
        logits, cph = self._forward(x.reshape(-1, H, W).astype(DTYPE), True)
        return logits, cph, self._allowed(x, g)

    def log_unit_probs(self, x):
        """Normalized log p(u | <u) (B, U, K) and the conditional phases (or None)."""
        if not self.normalize:
            raise ValueError(
                f"{type(self).__name__}(normalize=False) is an unnormalized ansatz: "
                "it has no conditionals to sample from, use an MCMC sampler"
            )
        logits, cph, allowed = self._unit_logits(x)
        if allowed is not None:
            logits = jnp.where(allowed, logits, jnp.asarray(NEG, logits.dtype))
        logp = jax.nn.log_softmax(logits, axis=-1)
        if allowed is not None:
            logp = jnp.where(allowed, logp, jnp.asarray(FLOOR, logp.dtype))
        return logp, cph

    def __call__(self, x):
        """log psi (B,), complex."""
        g = self.grid()
        x = self._flat(x)
        if self.normalize:
            logp, cph = self.log_unit_probs(x)
        else:
            logp, cph, _ = self._unit_logits(
                x
            )  # an MCMC sampler stays inside the Sz sector
        o = self._outcomes(x, g)[..., None]
        log_psi = 0.5 * jnp.take_along_axis(logp, o, -1)[..., 0].sum(-1)
        phase = jnp.zeros_like(log_psi)
        if cph is not None:
            phase = phase + jnp.take_along_axis(cph, o, -1)[..., 0].sum(-1)
        if self.phase in FULL_PHASES:
            H, W = self.lattice_size
            phase = phase + self._forward(
                x.reshape(-1, H, W).astype(DTYPE), False
            ).astype(phase.dtype)
        return log_psi.astype(jnp.complex128) + 1j * phase.astype(jnp.complex128)

    def log_mixture(self, x):
        """log of the sampled distribution, log p(x) (B,): the AR distribution itself."""
        g = self.grid()
        x = self._flat(x)
        logp, _ = self.log_unit_probs(x)
        o = self._outcomes(x, g)[..., None]
        return jnp.take_along_axis(logp, o, -1)[..., 0].sum(-1)

    def log_abs2(self, x):
        """log |psi(x)|^2 = log p(x) (the phase does not enter); the sum of the unit logits if normalize=False."""
        if self.normalize:
            return self.log_mixture(x)
        g = self.grid()
        x = self._flat(x)
        logits, _, _ = self._unit_logits(x)
        o = self._outcomes(x, g)[..., None]
        return jnp.take_along_axis(logits, o, -1)[..., 0].sum(-1)

    def unit_conditional(self, x, index):
        """p(u = o | <u) (B, K) of the unit `index` (natural unit index)."""
        logp, _ = self.log_unit_probs(x)
        return jnp.exp(logp[:, index, :])

    def conditionals_log_psi(self, x):
        """
        Per-site conditional log-amplitudes (B, N, 2), natural site order:
        1/2 log p(s_i | earlier spins) for s_i = +1, -1. The spins of one unit
        are conditioned in their patch order on the ones of x.
        """
        g = self.grid()
        x = self._flat(x)
        B = x.shape[0]
        logp, _ = self.log_unit_probs(x)
        if g.m == 1:
            return 0.5 * logp  # unit u is site u
        l = (x[:, g.sites] < 0).astype(jnp.int32)  # (B, U, m)
        bits = jnp.asarray(g.bits)  # (K, m)
        neg = jnp.asarray(NEG, logp.dtype)
        cond = []
        for j in range(g.m):
            if j == 0:
                match = jnp.ones(logp.shape, bool)
            else:
                match = jnp.all(bits[None, None, :, :j] == l[:, :, None, :j], axis=-1)
            lz = jax.nn.logsumexp(jnp.where(match, logp, neg), axis=-1)
            lv = [
                jax.nn.logsumexp(
                    jnp.where(match & (bits[:, j] == v), logp, neg), axis=-1
                )
                - lz
                for v in (0, 1)
            ]
            cond.append(jnp.stack(lv, axis=-1))  # (B, U, 2)
        cond = jnp.stack(cond, axis=2).reshape(B, g.U * g.m, 2)
        return 0.5 * cond[:, jnp.asarray(g.site_unit * g.m + g.site_pos), :]
