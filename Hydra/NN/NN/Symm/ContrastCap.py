import dataclasses
from fractions import Fraction

import flax.linen as nn
import jax
import jax.numpy as jnp

from ..FluxModules.Sequivariant import Sequivariant, SequivariantX
from ..SingleModules.FluxFunc import cap_log_modulus, modulus_scale
from .C4v import C4v
from .Z2 import Z2

CONTRAST_BOUNDS = ("symmetric", "upper")


def neel_configuration(lattice_size, dtype):
    """Neel state (1, L0, L1, 1): spin (-1)^(y + x), +1 on site (0, 0)."""
    y, x = jnp.meshgrid(*(jnp.arange(n) for n in lattice_size), indexing="ij")
    return jnp.where((y + x) % 2 == 0, 1, -1).astype(dtype)[None, ..., None]


def bound_contrast(contrast, s, bound):
    """The contrast mapped into (-s, s) ("symmetric") or below s ("upper")."""
    if bound == "symmetric":
        return s * jnp.tanh(contrast / s)
    return cap_log_modulus(contrast, s)


def neel_log_modulus(worker, variables, neel):
    """
    Re log psi(Neel) of the unbound `worker` with `variables`, exact value and
    first derivatives. Its JVP rule computes the gradient g once and returns
    <g, d variables>: under the per-sample vmap of the SR Jacobian the anchor
    does not depend on the sample, so its passes run once per call instead of
    once per sample. A JVP rule (not a VJP one) keeps jax.jvp working.
    """

    def value(v):
        return worker.apply(v, neel).real.reshape(())

    @jax.custom_jvp
    def anchor(v):
        return value(v)

    @anchor.defjvp
    def anchor_jvp(primals, tangents):
        (v,), (dv,) = primals, tangents
        val, grad = jax.value_and_grad(value)(v)
        pairs = zip(jax.tree.leaves(grad), jax.tree.leaves(dv))
        return val, sum(jnp.vdot(g, d) for g, d in pairs).astype(val.dtype)

    return anchor(variables)


@dataclasses.dataclass(frozen=True)
class WrappedSector:
    """Symmetries of the wrapped network: momentum n (k = 2 pi n / L), Z2
    parity (+1, -1) and C4v irrep; None where the network does not have one."""

    momentum: tuple[int, int] | None = None
    z2_parity: int | None = None
    c4v_irrep: str | None = None


def find_sector(module):
    """WrappedSector of the symmetry modules (Sequivariant, Z2, C4v) inside module."""
    found = {}

    def visit(m):
        if not isinstance(m, nn.Module):
            return
        if isinstance(m, (Sequivariant, SequivariantX)):
            found.setdefault("momentum", tuple(m.irrep))
        elif isinstance(m, Z2) and not m.symm_modulus:
            found.setdefault("z2_parity", 1 if m.trivial_Z2 else -1)
        elif isinstance(m, C4v):
            found.setdefault("c4v_irrep", m.irrep)
        for field in dataclasses.fields(m):
            if field.name in ("parent", "name"):
                continue
            value = getattr(m, field.name, None)
            for child in value if isinstance(value, (tuple, list)) else (value,):
                if isinstance(child, nn.Module):
                    visit(child)

    visit(module)
    return WrappedSector(**found)


def sector_problem(lattice_size, sector, bound):
    """Why the Neel anchor or the bound do not fit the sector, or None.

    psi(Neel) != 0 needs chi(g) = 1 on the elements that fix Neel: T_(1,1),
    and with Z2 also Z2 T_(1,0) and Z2 T_(0,1) (a translation by one site flips
    Neel), so e^{i(k_y + k_x)} = 1 and, with Z2, e^{ik_y} = e^{ik_x} = parity.
    C4v fixes Neel only in A1 (with Z2 even if Z2 is on). "symmetric" also
    needs every character trivial, or it lifts the configurations forbidden by
    symmetry: k = (0, 0), Z2 even, C4v A1.
    """
    if lattice_size[0] % 2 or lattice_size[1] % 2:
        return (
            f"lattice {tuple(lattice_size)}: the Neel state is periodic and has "
            "Sz = 0 only with both sides even"
        )
    phases = None
    if sector.momentum is not None:
        phases = [
            Fraction(n, side) % 1 for n, side in zip(sector.momentum, lattice_size)
        ]
        if sum(phases) % 1:
            return (
                f"momentum {sector.momentum} on {tuple(lattice_size)}: psi(Neel) = 0 "
                "unless k_y + k_x = 0 mod 2 pi, e.g. k = (0, 0) or (pi, pi)"
            )
        if sector.z2_parity is not None:
            needed = Fraction(0) if sector.z2_parity == 1 else Fraction(1, 2)
            if any(f != needed for f in phases):
                return (
                    f"momentum {sector.momentum} with Z2 parity {sector.z2_parity}: "
                    "psi(Neel) = 0 unless e^{ik_y} = e^{ik_x} = parity, i.e. "
                    "k = (0, 0) with Z2 even or k = (pi, pi) with Z2 odd"
                )
    if sector.c4v_irrep is not None and (
        sector.c4v_irrep != "A1" or sector.z2_parity == -1
    ):
        return (
            f"C4v {sector.c4v_irrep} with Z2 parity {sector.z2_parity}: psi(Neel) = 0 "
            "unless C4v A1 (and Z2 even)"
        )
    if bound == "symmetric" and (
        (phases is not None and any(phases)) or sector.z2_parity == -1
    ):
        return (
            f'bound "symmetric" in the sector momentum {sector.momentum}, Z2 parity '
            f"{sector.z2_parity}: it lifts the configurations forbidden by symmetry "
            'from psi = 0; use it only with k = (0, 0) and Z2 even, else "upper"'
        )
    return None


class ContrastCap(nn.Module):
    """
    Bound on the contrast of the wrapped amplitude with the Neel state,

        c(x) = log|psi(x)| - log|psi(Neel)|,
        log psi_capped(x) = s tanh(c(x) / s) + i arg psi(x),   s = scale_per_site * N,

    with psi the whole symmetrized network inside (Sequivariant, Z2, C4v, Real),
    so it must be the outermost symmetry wrapper. Why: the small eigenvalues of
    the SR matrix can keep sharpening an already peaked |psi| without lowering
    the energy, until the sampler collapses on a few configurations. A bound
    on log|psi| itself would act on an arbitrary level (log psi is defined up
    to a constant that drifts during training); the contrast with a fixed
    configuration does not drift. Neel is the most probable configuration of
    the J1-J2 ground state for J2 <~ 0.6 (6x6, J2 = 0.5: the top sample of
    every converged state), so the tanh is linear where the samples are and
    only compresses the rare tails.

    scale_per_site = 0.45 (s = 16.2 on 6x6): the converged 6x6 states reach a
    contrast of -15.5 on the configurations connected to the samples, which
    0.4 (s = 14.4) cannot represent, while the two runs that collapsed reached
    -20.4 and +29.

    bound:
        "symmetric"  both sides. It lifts every amplitude to |psi| >= e^-s
                     |psi(Neel)|, so only for sectors without configurations
                     forbidden by symmetry: k = (0, 0) with Z2 even (and C4v
                     A1 on top).
        "upper"      c -> cap(c), the lower side untouched: zeros stay zeros,
                     the symmetry is exact in any sector where psi(Neel) != 0,
                     e.g. k = (pi, pi) with Z2 odd.
    In a sector where psi(Neel) = 0 by symmetry the contrast is infinite:
    neither works (sector_problem lists the conditions).

    The anchor is computed in the forward pass with its exact gradient
    (neel_log_modulus). The sector is checked when the network is built:
    ValueError if psi(Neel) = 0 by symmetry or the bound does not fit it.
    """

    ContrastCapWrap: nn.Module
    scale_per_site: float = 0.45
    bound: str = "symmetric"

    def setup(self):
        self.worker = self.ContrastCapWrap

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        if self.bound not in CONTRAST_BOUNDS:
            raise ValueError(
                f"ContrastCap bound={self.bound!r}, expected one of {CONTRAST_BOUNDS}"
            )
        lattice_size = x.shape[1:3]
        problem = sector_problem(lattice_size, find_sector(self.worker), self.bound)
        if problem is not None:
            raise ValueError(f"ContrastCap: {problem}")
        log_psi = self.worker(x)
        log_psi_neel = neel_log_modulus(
            self.worker.clone(parent=None, _deep_clone=True),
            self.worker.variables,
            neel_configuration(lattice_size, x.dtype),
        )
        contrast = log_psi.real - log_psi_neel
        s = modulus_scale(lattice_size, self.scale_per_site)
        return bound_contrast(contrast, s, self.bound) + 1j * log_psi.imag
