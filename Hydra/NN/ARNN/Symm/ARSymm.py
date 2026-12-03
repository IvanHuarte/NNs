"""
Symmetrization of autoregressive states by mixture over a group G:

    |psi(s)|^2 = 1/|G| sum_g |psi_AR(g s)|^2

This is still normalized and exactly sampled: draw t from psi_AR, draw g
uniformly and return g t (postprocess_samples, applied by Hydra's ARSampler).
The modulus is G-invariant for the whole configuration; the conditionals are
not (no causal order is invariant). Costs |G| network passes per log psi.

Phase, `phase_mode`:
    "project"  phi(s) = arg sum_g chi(g) psi_AR(g s), with the mixture modulus
               above. Exact symmetry eigenstate for the trivial irrep (the
               ground state: k = 0, Z2 even, A1). For other irreps it is NOT:
               the configurations whose projection vanishes by symmetry keep
               the (nonzero) mixture modulus (40-50 % of the weight in tests).
    "inherit"  the phase of the wrapped state at s itself: when that phase is
               already equivariant (the "full" phase of an AR module, or
               ARSplit with an equivariant phase network). Cheap: the |G|
               images only need |psi|^2 of the wrapped state (log_abs2: the AR
               distribution, without the phase network); the whole wrapped
               state is evaluated once. To keep psi exactly invariant, put it
               inside the wrappers that project (e.g. ARZ2 "project" outside,
               ARTraslation "inherit" inside, over ARSplit with a translation-
               invariant phase network such as Sequivariant k = 0 with coset).
    "amplitude" the amplitude projection
                   psi_P(s) = 1/|G| sum_g chi(g) psi_AR(g s)
               (interference between images, symmetry-forced zeros, any
               irrep). Not normalized, and |psi_P|^2 <= q(s) = 1/|G| sum_g
               |psi_AR(g s)|^2 (Cauchy-Schwarz), so it is sampled exactly by
               rejection: draw from the mixture q as above and accept with
               probability |psi_P|^2 / q (log_acceptance; ARSampler with
               "rejection": true). The acceptance rate is sum_s |psi_P|^2.
    "augment"  no symmetrization of psi: psi(s) = psi_AR(s), one network
               pass. Only the samples are symmetrized: ARSampler applies a
               random g to every final sample (postprocess_samples), so they
               are drawn from the mixture q above, NOT from |psi_AR|^2, and
               the VMC estimates are biased by that mismatch (data
               augmentation, no reweighting). MCMC samplers never call
               postprocess_samples: with them "augment" is the bare state.

Group action: (g s)_i = f_g s_{perm_g(i)} (site permutation, spin flip f_g).
The identity is always the element 0.

The fields mirror the Hydra.NN.NN wrappers (Traslation, Z2, C4v), so the same
config3 "symm_wrapper" block works for both kinds of networks; Hydra builds
these ones when the network is autoregressive. Options that only make sense
for the non-AR wrappers (save_memory, use_anchor, symm_modulus) are accepted
and ignored.
"""

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np

from ...NN.Symm.C4v import C4V_IRREPS

PHASE_MODES = ("project", "inherit", "amplitude", "augment")


def _child_log_abs2(child, x):
    """log |psi(x)|^2 of the wrapped state, without its phase when it can be skipped."""
    if hasattr(type(child), "log_abs2"):
        return child.log_abs2(x)
    return 2 * jnp.atleast_1d(child(x)).real


def _child_log_mixture(child, x):
    """log of the distribution the wrapped state is sampled from."""
    if hasattr(type(child), "log_mixture"):
        return child.log_mixture(x)
    return 2 * jnp.atleast_1d(child(x)).real


def translation_group(lattice_size, stride=(1, 1)):
    """perms (G, N): (g s) = roll(s, t) for t on the stride sublattice; t (G, 2)."""
    H, W = lattice_size
    sy, sx = stride
    idx = np.arange(H * W).reshape(H, W)
    shifts = [(ty, tx) for ty in range(0, H, sy) for tx in range(0, W, sx)]
    perms = np.stack([np.roll(idx, t, axis=(0, 1)).reshape(-1) for t in shifts])
    return perms.astype(np.int32), np.array(shifts)


def c4v_group(L):
    """The 8 point-group images about the array center, as in NN.Symm.C4v (r^k s^m)."""
    idx = np.arange(L * L).reshape(L, L)
    s = idx.T
    return np.stack(
        [np.rot90(y, k).reshape(-1) for y in (idx, s) for k in range(4)]
    ).astype(np.int32)


class _ARGroupMixture(nn.Module):
    """Shared code: subclasses give wrapped(), group() -> (perms, flips, chars)."""

    def wrapped(self):  # pragma: no cover (abstract)
        raise NotImplementedError

    def group(self, N):  # pragma: no cover (abstract)
        raise NotImplementedError

    def _images(self, x):
        """(B, G, N) images g x, and the group data."""
        x = jnp.atleast_2d(x)
        B, N = x.shape[0], int(np.prod(x.shape[1:]))
        x = x.reshape(B, N)
        perms, flips, chars = self.group(N)
        xg = x[:, perms] * jnp.asarray(flips, x.dtype)[None, :, None]
        return xg, chars

    def __call__(self, x):
        child = self.wrapped()
        if self.phase_mode not in PHASE_MODES:
            raise ValueError(
                f"phase_mode={self.phase_mode!r}, expected one of {PHASE_MODES}"
            )
        if self.phase_mode == "augment":
            return jnp.atleast_1d(
                child(jnp.atleast_2d(x).reshape(-1, self._n(x)))
            ).astype(jnp.complex128)
        if self.phase_mode == "inherit":
            phase = jnp.atleast_1d(
                child(jnp.atleast_2d(x).reshape(-1, self._n(x)))
            ).imag
            return 0.5 * self.log_abs2(x).astype(jnp.complex128) + 1j * phase.astype(
                jnp.complex128
            )
        xg, chars = self._images(x)
        B, G, N = xg.shape
        lp = (
            jnp.atleast_1d(child(xg.reshape(B * G, N)))
            .reshape(B, G)
            .astype(jnp.complex128)
        )
        re = lp.real
        shift = jax.lax.stop_gradient(re.max(axis=1, keepdims=True))
        if self.phase_mode == "amplitude":
            z = (jnp.asarray(chars)[None, :] * jnp.exp(lp - shift)).sum(axis=1) / G
            null = jnp.abs(z) < 1e-150  # forced zero: tiny amplitude, no NaN
            return shift[:, 0] + jnp.log(jnp.where(null, 1e-150 + 0j, z))
        log_mod = 0.5 * (jax.nn.logsumexp(2 * re, axis=1) - np.log(G))
        z = (jnp.asarray(chars)[None, :] * jnp.exp(lp - shift)).sum(axis=1)
        phase = jnp.angle(z + 1e-300)
        return log_mod.astype(jnp.complex128) + 1j * phase.astype(jnp.complex128)

    @staticmethod
    def _n(x):
        x = jnp.atleast_2d(x)
        return int(np.prod(x.shape[1:]))

    def log_abs2(self, x):
        """log |psi(x)|^2: mixture of the wrapped |psi|^2 (no phase work) unless amplitude-projected."""
        if self.phase_mode == "amplitude":
            return 2 * jnp.atleast_1d(self(x)).real
        if self.phase_mode == "augment":
            return _child_log_abs2(
                self.wrapped(), jnp.atleast_2d(x).reshape(-1, self._n(x))
            )
        xg, _ = self._images(x)
        B, G, N = xg.shape
        la = _child_log_abs2(self.wrapped(), xg.reshape(B * G, N)).reshape(B, G)
        return jax.nn.logsumexp(la, axis=1) - np.log(G)

    def log_mixture(self, x):
        """log q(x) = log 1/|G| sum_g q_child(g x): the distribution ARSampler draws from."""
        xg, _ = self._images(x)
        B, G, N = xg.shape
        lq = _child_log_mixture(self.wrapped(), xg.reshape(B * G, N)).reshape(B, G)
        return jax.nn.logsumexp(lq, axis=1) - np.log(G)

    def log_acceptance(self, x):
        """log(|psi(x)|^2 / q(x)) <= 0: rejection step of the amplitude projection."""
        la = 2 * jnp.atleast_1d(self(x)).real - self.log_mixture(x)
        return jnp.minimum(la, 0.0)

    def postprocess_samples(self, x, key):
        k_child, k_g = jax.random.split(key)
        x = self.wrapped().postprocess_samples(x, k_child)
        perms, flips, _ = self.group(x.shape[1])
        g = jax.random.randint(k_g, (x.shape[0],), 0, perms.shape[0])
        x = jnp.take_along_axis(x, jnp.asarray(perms)[g], axis=1)
        return x * jnp.asarray(flips, x.dtype)[g][:, None]

    # --- AR interface of the (unsymmetrized) wrapped state, used for sampling
    def log_unit_probs(self, x):
        return self.wrapped().log_unit_probs(x)

    def unit_conditional(self, x, index):
        return self.wrapped().unit_conditional(x, index)

    def conditionals_log_psi(self, x):
        return self.wrapped().conditionals_log_psi(x)

    def unit_layout(self):
        return self.wrapped().unit_layout()

    def site_order(self):
        return self.wrapped().site_order()


class ARTraslation(_ARGroupMixture):
    """Mixture over the translations by multiples of `stride` (all of them by default)."""

    TWrap: nn.Module
    lattice_size: tuple = None
    irrep: tuple = (0, 0)
    stride: tuple = (1, 1)
    phase_mode: str = "project"
    save_memory: bool = False  # accepted for config compatibility, unused
    use_anchor: bool = False  # accepted for config compatibility, unused

    def wrapped(self):
        return self.TWrap

    def group(self, N):
        H, W = self.lattice_size
        perms, t = translation_group((H, W), tuple(self.stride))
        k = 2 * np.pi * np.array([self.irrep[0] / H, self.irrep[1] / W])
        chars = np.exp(-1j * (t @ k))  # psi_k(s) = sum_t e^{-i k.t} psi(roll(s, t))
        return perms, np.ones(len(perms)), chars


class ARZ2(_ARGroupMixture):
    """Mixture over the global spin flip; trivial_Z2=False projects on the odd sector."""

    Z2Wrap: nn.Module
    trivial_Z2: bool = True
    phase_mode: str = "project"
    symm_modulus: bool = False  # accepted for config compatibility, unused

    def wrapped(self):
        return self.Z2Wrap

    def group(self, N):
        perms = np.tile(np.arange(N, dtype=np.int32), (2, 1))
        return (
            perms,
            np.array([1.0, -1.0]),
            np.array([1.0, 1.0 if self.trivial_Z2 else -1.0]),
        )


# subgroups of C4v as indices into c4v_group (r^k s^m, index k + 4 m; s = transpose): the mixture over a subgroup is
# still sampled exactly and costs |H| images. On 4x4 the transpose alone ("Cs") gives most of the C4v gain of a
# raster-ordered AR modulus (symm_sampling/report.md)
C4V_SUBGROUPS = {
    "C4v": (0, 1, 2, 3, 4, 5, 6, 7),
    "C4": (0, 1, 2, 3),
    "C2": (0, 2),
    "Cs": (0, 4),
    "D2d": (0, 2, 4, 6),
}


class ARC4v(_ARGroupMixture):
    """Mixture over the point-group operations of a square lattice (irrep A1, A2, B1, B2): the 8 of C4v, or the
    elements of the subgroup "C4", "C2", "Cs" (transpose) or "D2d" (diagonal mirrors), see C4V_SUBGROUPS."""

    C4vWrap: nn.Module
    lattice_size: tuple = None
    irrep: str = "A1"
    phase_mode: str = "project"
    subgroup: str = "C4v"

    def wrapped(self):
        return self.C4vWrap

    def group(self, N):
        H, W = self.lattice_size
        if H != W:
            raise ValueError(f"ARC4v needs a square lattice, got {self.lattice_size}")
        if self.subgroup not in C4V_SUBGROUPS:
            raise ValueError(
                f"ARC4v subgroup {self.subgroup!r}, expected one of {sorted(C4V_SUBGROUPS)}"
            )
        sel = np.array(C4V_SUBGROUPS[self.subgroup])
        a, b = C4V_IRREPS[self.irrep]
        chars = np.array([a**k * b**m for m in range(2) for k in range(4)], dtype=float)
        return c4v_group(H)[sel], np.ones(len(sel)), chars[sel]
