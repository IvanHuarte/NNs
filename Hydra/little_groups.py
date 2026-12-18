"""
Little groups of the square lattice: the point operations of the C4v wrapper
that keep a momentum, their irreducible representations (irreps) and the
projectors onto them.

A point operation g maps a state of momentum q to momentum g q. Only the
operations that keep q (modulo the reciprocal lattice) act inside the momentum
sector; they form the little group G_q, and a sector of translations x point
group x spin flip is labelled (q, z2, rho): momentum, spin-flip parity and an
irrep rho of G_q. The momenta g q of one q form its star; the catalog lists one
momentum per star.

Conventions (those of Hydra/exact_diagonalization.py and the NN wrappers):

- Sites: the configuration reshaped to the grid (L_y, L_x), row-major; y is
  axis 0, x is axis 1, site index y * L_x + x.
- An operation acts on configurations as a gather, (g s)[i] = s[perm_g[i]];
  the translation T_t is np.roll by t = (t_y, t_x).
- Momentum label q = (q_y, q_x), integers modulo L: a state of momentum q obeys
  psi(T_t s) = exp(+2 pi i q.t / L) psi(s) (irrep_exact_diag, Sequivariant).
- Point operations: the 8 images r^k s^m of the C4v wrapper (Symm/C4v.py,
  c4v_images), r the 90 degree rotation of the array, s its transpose, about
  the centre of the array (a plaquette for even L, a site for odd L). Names,
  in that order: E, C4 = r, C2, C4^3, sigma_d = s (x <-> y), sigma_y = r s
  (y -> -y), sigma_d' = r^2 s (antidiagonal), sigma_x = r^3 s (x -> -x).
- g is in G_q when U_g maps the q sector onto itself: g T_t g^-1 is a
  translation with the character of T_t, for the generators t of the
  translations. It is checked on the permutations themselves, so the little
  group is that of the operations the wrapper applies.
- Projection onto row i of an irrep rho of dimension d, in the form a wrapper
  evaluates it (the primitive projector):

      psi_rho,i(s) = sum_{g in G_q} w_i(g) psi(g s),   w_i(g) = d / |G_q| D_ii(g).

  For d = 1, w(g) = chi(g) / |G_q|: the C4v wrapper computes |G| times this,
  psi(x) = sum_g chi(g) psi_w(g x). As an operator, P = sum_g conj(w_i(g)) U_g
  with U_g |s> = |g s>.

Names of the irreps, from their characters:

- C4v (Gamma and M): A1, A2, B1, B2, E as in Symm/C4v.C4V_IRREPS: B1 even and
  B2 odd under the axial mirrors sigma_x, sigma_y, the opposite under sigma_d.
- C2v (X): A1, A2 (C2 = +1); B1, B2 (C2 = -1), B1 even under the mirror whose
  line contains q.
- Cs (one mirror): A' even, A'' odd. C1: A.
- Rows of E: row 0 even and row 1 odd under sigma_x (ROW_MIRRORS).

Origin: a name follows the operations of the wrapper, about the centre of the
array. With the origin on a site, as NetKet and the crystallographic tables
put it, each operation differs by a translation t_g and its character by
exp(+2 pi i q.t_g / L). The names agree at Gamma, on the lines Gamma-X and
Gamma-M and at the general position; on an even lattice they differ at
M = (L/2, L/2) (A1 <-> B2, A2 <-> B1, E stays), at X and on the line X-M.
Irrep.site_name gives the name with the origin on site (0, 0).
"""

from __future__ import annotations

import functools
import itertools
from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "Catalog",
    "Irrep",
    "LittleGroup",
    "LittleGroupError",
    "POINT_OPERATION_NAMES",
    "PointOperation",
    "PointProjector",
    "ProjectiveRepresentationError",
    "irrep_catalog",
    "little_group",
    "little_group_operations",
    "momentum_problem",
    "point_group_name",
    "star_representatives",
    "translation_permutation",
    "wrapper_point_operations",
    "wrapper_projector",
]

# Order of Symm/C4v.c4v_images: r^k s^m, index k + 4 m.
POINT_OPERATION_NAMES = (
    "E",
    "C4",
    "C2",
    "C4^3",
    "sigma_d",
    "sigma_y",
    "sigma_d'",
    "sigma_x",
)
MIRRORS = ("sigma_x", "sigma_y", "sigma_d", "sigma_d'")
# Mirrors that fix the rows of an irrep of d > 1, tried in this order: row 0 is
# even under the first one that splits the space (sigma_x for E).
ROW_MIRRORS = MIRRORS
# Group names by their operations (subgroups of C4v that occur as little groups
# or as symmetry groups of a Hamiltonian).
GROUP_NAMES = {
    frozenset(POINT_OPERATION_NAMES): "C4v",
    frozenset(("E", "C4", "C2", "C4^3")): "C4",
    frozenset(("E", "C2", "sigma_x", "sigma_y")): "C2v",
    frozenset(("E", "C2", "sigma_d", "sigma_d'")): "C2v(d)",
    frozenset(("E", "C2")): "C2",
    frozenset(("E",)): "C1",
    **{frozenset(("E", mirror)): "Cs" for mirror in MIRRORS},
}
# Characters and matrix entries are sums of roots of unity of order one;
# NetKet computes them in float64, so two that agree to this are equal.
CHARACTER_TOLERANCE = 1e-8


class LittleGroupError(ValueError):
    """A lattice, momentum or set of operations the little groups cannot handle."""


class ProjectiveRepresentationError(LittleGroupError):
    """The point operations act on the momentum sector only up to phases."""


@dataclass(frozen=True)
class PointOperation:
    """One point operation of the C4v wrapper as a site permutation.

    Attributes:
        name: One of POINT_OPERATION_NAMES.
        permutation: Int array (N,), the gather (g s)[i] = s[permutation[i]].
        matrix: Int array (2, 2), linear part in (y, x) coordinates: the
            content of site r moves to matrix @ r + shift (mod L).
        shift: (t_y, t_x), where the content of site (0, 0) moves: g is the
            same operation about site (0, 0) followed by the translation T_shift.
    """

    name: str
    permutation: np.ndarray = field(repr=False)
    matrix: np.ndarray = field(repr=False)
    shift: tuple[int, int]


@dataclass(frozen=True)
class Irrep:
    """An irrep of a little group, in a basis fixed by the group.

    Attributes:
        name: Name by the characters of the wrapper's operations (module
            docstring).
        site_name: Name of the same sector with the operations about site
            (0, 0) (NetKet, crystallographic tables).
        dimension: d.
        characters: chi(g), one per operation of the little group, in its order.
        matrices: Complex array (|G_q|, d, d), D(g) in the fixed basis.
    """

    name: str
    site_name: str
    dimension: int
    characters: tuple[complex, ...]
    matrices: np.ndarray = field(repr=False)

    def weights(self, row: int = 0) -> np.ndarray:
        """w(g) = d / |G_q| D_rr(g) of the primitive projector onto row ``row``."""
        if not 0 <= row < self.dimension:
            raise LittleGroupError(
                f"row {row} of irrep {self.name} (dimension {self.dimension})"
            )
        return self.dimension / len(self.matrices) * self.matrices[:, row, row]


@dataclass(frozen=True)
class PointProjector:
    """Primitive projector onto one row of an irrep of the little group of q.

    (P psi)(s) = sum_g weights[g] psi(g s) over ``operations``. momentum None:
    the projection of the wrapper itself (wrapper_projector).
    """

    momentum: tuple[int, int] | None
    irrep: str
    row: int
    operations: tuple[PointOperation, ...]
    weights: np.ndarray = field(repr=False)


def wrapper_projector(lattice_size, irrep, subgroup="C4v") -> PointProjector:
    """
    The projection the C4v wrapper applies, psi(s) -> sum_g chi(g) psi(g s),
    normalized: weights chi(g) / |G| over its operations (ARC4v: those of
    ``subgroup``, Hydra/NN/ARNN/Symm/ARSymm.C4V_SUBGROUPS). Valid at any
    momentum whose little group holds them (sector_compatibility, rule (a));
    momentum None.
    """
    from Hydra.NN.ARNN.Symm.ARSymm import C4V_SUBGROUPS
    from Hydra.NN.NN.Symm.C4v import C4V_IRREPS

    if irrep not in C4V_IRREPS or subgroup not in C4V_SUBGROUPS:
        raise LittleGroupError(
            f"C4v wrapper irrep {irrep!r} over {subgroup!r}: expected one of "
            f"{sorted(C4V_IRREPS)} over one of {sorted(C4V_SUBGROUPS)}"
        )
    a, b = C4V_IRREPS[irrep]
    elements = C4V_SUBGROUPS[subgroup]
    operations = wrapper_point_operations(lattice_size)
    return PointProjector(
        momentum=None,
        irrep=irrep,
        row=0,
        operations=tuple(operations[i] for i in elements),
        weights=np.array(
            [a ** (i % 4) * b ** (i // 4) / len(elements) for i in elements],
            dtype=float,
        ),
    )


@dataclass(frozen=True)
class LittleGroup:
    """The little group of one momentum and its irreps.

    Attributes:
        lattice_size: (L_y, L_x).
        momentum: (q_y, q_x), 0 <= q < L.
        star: The momenta g q of the point group, sorted.
        operations: The operations of G_q, in POINT_OPERATION_NAMES order.
        name: Name of G_q (point_group_name).
        irreps: The irreps of G_q, ordered by dimension and characters.
    """

    lattice_size: tuple[int, int]
    momentum: tuple[int, int]
    star: tuple[tuple[int, int], ...]
    operations: tuple[PointOperation, ...]
    name: str
    irreps: tuple[Irrep, ...]

    @property
    def operation_names(self) -> tuple[str, ...]:
        return tuple(op.name for op in self.operations)

    def irrep(self, name: str) -> Irrep:
        """The irrep called ``name`` (wrapper names)."""
        for irrep in self.irreps:
            if irrep.name == name:
                return irrep
        raise LittleGroupError(
            f"no irrep {name!r} at momentum {self.momentum} (little group "
            f"{self.name}: {[irrep.name for irrep in self.irreps]})"
        )

    def projector(self, name: str, row: int = 0) -> PointProjector:
        """Primitive projector onto row ``row`` of irrep ``name``."""
        irrep = self.irrep(name)
        return PointProjector(
            momentum=self.momentum,
            irrep=name,
            row=row,
            operations=self.operations,
            weights=irrep.weights(row),
        )


@dataclass(frozen=True)
class Catalog:
    """One little group per star of momenta, each with every spin-flip parity.

    Attributes:
        lattice_size: (L_y, L_x).
        operations: The point operations the catalog uses.
        parities: (0, 1) with the spin flip (0 even, 1 odd), (None,) without.
        little_groups: One per star, in star_representatives order.
    """

    lattice_size: tuple[int, int]
    operations: tuple[PointOperation, ...]
    parities: tuple[int | None, ...]
    little_groups: tuple[LittleGroup, ...]

    @property
    def n_sectors(self) -> int:
        """Number of (q, z2) pairs, one q per star."""
        return len(self.little_groups) * len(self.parities)

    @property
    def n_projectors(self) -> int:
        """Number of primitive projectors (q, z2, rho, row), one q per star."""
        rows = sum(irrep.dimension for lg in self.little_groups for irrep in lg.irreps)
        return rows * len(self.parities)


# ----------------------------------------------------------------------------
# Operations


def translation_permutation(lattice_size, shift) -> np.ndarray:
    """Gather of the translation T_shift, np.roll of the grid by shift = (t_y, t_x)."""
    sites = np.arange(int(np.prod(lattice_size))).reshape(lattice_size)
    return np.roll(sites, tuple(shift), axis=(0, 1)).reshape(-1)


@functools.cache
def _wrapper_point_operations(lattice_size) -> tuple[PointOperation, ...]:
    from Hydra.NN.NN.Symm.C4v import c4v_images

    L = lattice_size[0]
    sites = np.arange(L * L).reshape(1, L, L, 1)
    images = np.asarray(c4v_images(sites)).reshape(8, L * L)
    return tuple(
        _point_operation(name, permutation, lattice_size)
        for name, permutation in zip(POINT_OPERATION_NAMES, images, strict=True)
    )


def wrapper_point_operations(lattice_size) -> tuple[PointOperation, ...]:
    """The 8 operations of the C4v wrapper (c4v_images) on an L x L lattice.

    Raises:
        LittleGroupError: If the lattice is not square or L < 3 (a 90 degree
            rotation of a 2 x 2 torus is not a faithful point operation).
    """
    lattice_size = tuple(int(n) for n in lattice_size)
    if len(lattice_size) != 2 or lattice_size[0] != lattice_size[1]:
        raise LittleGroupError(
            f"the C4v wrapper needs a square lattice, got {lattice_size}"
        )
    if lattice_size[0] < 3:
        raise LittleGroupError(
            f"point operations need L >= 3, got the lattice {lattice_size}"
        )
    return _wrapper_point_operations(lattice_size)


def _point_operation(name, permutation, lattice_size) -> PointOperation:
    """Linear part and shift of a site permutation; error if it is not affine."""
    L_y, L_x = lattice_size
    destination = np.argsort(permutation)  # content of site j moves to destination[j]
    grid = np.stack(np.unravel_index(destination, lattice_size), axis=-1)  # (N, 2)
    origin = grid[0]
    columns = [
        (grid[np.ravel_multi_index(unit, lattice_size)] - origin + 1) % (L_y, L_x) - 1
        for unit in ((1, 0), (0, 1))
    ]
    matrix = np.stack(columns, axis=1)
    sites = np.stack(np.unravel_index(np.arange(L_y * L_x), lattice_size), axis=-1)
    if not np.array_equal((sites @ matrix.T + origin) % (L_y, L_x), grid):
        raise LittleGroupError(
            f"operation {name} is not a point operation of the lattice"
        )
    permutation = np.array(permutation)
    for array in (permutation, matrix):
        array.flags.writeable = False  # operations are cached and shared
    return PointOperation(
        name=name,
        permutation=permutation,
        matrix=matrix,
        shift=(int(origin[0]), int(origin[1])),
    )


def _compose(outer, inner) -> np.ndarray:
    """Gather of outer o inner (inner acts first)."""
    return inner[outer]


def _translation_of(permutation, lattice_size) -> tuple[int, int] | None:
    """t if the gather is the translation T_t, else None."""
    y, x = np.unravel_index(permutation[0], lattice_size)  # T_t sends -t to 0
    shift = (int(-y % lattice_size[0]), int(-x % lattice_size[1]))
    if np.array_equal(permutation, translation_permutation(lattice_size, shift)):
        return shift
    return None


def _phase_is_trivial(momentum, shift, lattice_size) -> bool:
    """exp(2 pi i q.t / L) == 1, in integers."""
    L_y, L_x = lattice_size
    return (momentum[0] * shift[0] * L_x + momentum[1] * shift[1] * L_y) % (
        L_y * L_x
    ) == 0


# ----------------------------------------------------------------------------
# Little group


def little_group_operations(
    lattice_size, momentum, *, operations=None, stride=(1, 1)
) -> tuple[PointOperation, ...]:
    """The operations g that map the sector of ``momentum`` onto itself.

    The sector is that of the translation group generated by T_(s_y, 0) and
    T_(0, s_x) (``stride``; (1, 1): every translation, an exact momentum),
    with the characters of ``momentum``, the label on the full lattice. g keeps
    it when g T g^-1 is in that group and has the same character, for both
    generators.

    Args:
        lattice_size: (L, L).
        momentum: (q_y, q_x) on the full lattice.
        operations: Point operations to test (default: the C4v wrapper's).
        stride: (s_y, s_x), dividing (L_y, L_x).
    """
    lattice_size = tuple(int(n) for n in lattice_size)
    if operations is None:
        operations = wrapper_point_operations(lattice_size)
    momentum = _checked_momentum(momentum, lattice_size)
    if any(L % s for L, s in zip(lattice_size, stride, strict=True)):
        raise LittleGroupError(f"stride {stride} does not divide {lattice_size}")
    generators = [(stride[0], 0), (0, stride[1])]
    return tuple(
        op
        for op in operations
        if all(
            _keeps_character(op, shift, momentum, stride, lattice_size)
            for shift in generators
        )
    )


def _keeps_character(op, shift, momentum, stride, lattice_size) -> bool:
    """g T_shift g^-1 is a translation of the stride's group with the character of T_shift."""
    translation = translation_permutation(lattice_size, shift)
    conjugate = _compose(
        op.permutation, _compose(translation, np.argsort(op.permutation))
    )
    image = _translation_of(conjugate, lattice_size)
    if image is None:
        raise LittleGroupError(f"{op.name} does not map translations onto translations")
    in_group = all(t % s == 0 for t, s in zip(image, stride, strict=True))
    difference = tuple(a - b for a, b in zip(image, shift, strict=True))
    return in_group and _phase_is_trivial(momentum, difference, lattice_size)


def momentum_problem(lattice_size, momentum, names, *, stride=(1, 1)) -> str | None:
    """
    Why the point operations ``names`` do not all keep ``momentum`` (the label
    on the full lattice, modulo L/s for a stride s), or None: a projection
    over them would mix the momenta of the star of q.
    """
    kept = [
        op.name for op in little_group_operations(lattice_size, momentum, stride=stride)
    ]
    missing = [name for name in names if name not in kept]
    if not missing:
        return None
    L_y, L_x = lattice_size
    modulo = "" if tuple(stride) == (1, 1) else f" (modulo the stride {tuple(stride)})"
    return (
        f"at momentum {tuple(momentum)}{modulo} of the {L_y}x{L_x} lattice, "
        f"{', '.join(missing)} do not keep q (its little group is "
        f"{point_group_name(kept)} {{{', '.join(kept)}}}), so the projection "
        "mixes the momenta of its star. Use a momentum whose little group holds "
        f"every operation of the wrapper, e.g. (0, 0) or ({L_y // 2}, {L_x // 2}), "
        "or no point-group wrapper (irrep_catalog.py lists the little group of "
        "every momentum)"
    )


def point_group_name(names) -> str:
    """C4v, C2v, Cs, C1... from the names of the operations."""
    names = frozenset(names)
    return GROUP_NAMES.get(names, f"order-{len(names)} group")


def little_group(lattice_size, momentum, *, operations=None) -> LittleGroup:
    """Little group of ``momentum`` (exact momentum) and its irreps.

    Args:
        lattice_size: (L, L).
        momentum: (q_y, q_x), integers modulo L.
        operations: The point group (default: the 8 operations of the C4v
            wrapper); a subset must be a group (e.g. the operations that
            commute with a Hamiltonian).

    Raises:
        LittleGroupError: If the lattice or the momentum does not fit, or the
            operations are not a group.
        ProjectiveRepresentationError: If the operations of G_q multiply only up
            to a translation with a nontrivial character (never for the
            wrapper's operations, which compose exactly).
    """
    lattice_size = tuple(int(n) for n in lattice_size)
    if operations is None:
        operations = wrapper_point_operations(lattice_size)
    momentum = _checked_momentum(momentum, lattice_size)
    kept = little_group_operations(lattice_size, momentum, operations=operations)
    _check_closure(kept, momentum, lattice_size)
    return LittleGroup(
        lattice_size=lattice_size,
        momentum=momentum,
        star=_star(momentum, operations, lattice_size),
        operations=kept,
        name=point_group_name(op.name for op in kept),
        irreps=_irreps(kept, momentum, lattice_size),
    )


def _checked_momentum(momentum, lattice_size) -> tuple[int, int]:
    momentum = tuple(int(q) for q in momentum)
    if len(momentum) != 2 or not all(
        0 <= q < L for q, L in zip(momentum, lattice_size, strict=True)
    ):
        raise LittleGroupError(
            f"momentum must be (q_y, q_x) with 0 <= q < L on {lattice_size}, "
            f"got {momentum}"
        )
    return momentum


def _star(momentum, operations, lattice_size) -> tuple[tuple[int, int], ...]:
    """The momenta g q (U_g maps momentum q to matrix @ q)."""
    return tuple(
        sorted(
            {
                tuple(int(c) for c in (op.matrix @ momentum) % lattice_size)
                for op in operations
            }
        )
    )


def _check_closure(operations, momentum, lattice_size):
    """g h is an operation of the group, up to a translation of trivial phase."""
    known = {op.permutation.tobytes(): op for op in operations}
    for g, h in itertools.product(operations, repeat=2):
        product = _compose(g.permutation, h.permutation)
        if product.tobytes() in known:
            continue
        matrix = g.matrix @ h.matrix
        partner = next(
            (op for op in operations if np.array_equal(op.matrix, matrix)), None
        )
        if partner is None:
            raise LittleGroupError(
                f"the operations {[op.name for op in operations]} are not a group: "
                f"{g.name} {h.name} is none of them"
            )
        shift = _translation_of(
            _compose(product, np.argsort(partner.permutation)), lattice_size
        )
        if shift is None or not _phase_is_trivial(momentum, shift, lattice_size):
            raise ProjectiveRepresentationError(
                f"at momentum {momentum}, {g.name} {h.name} = T_{shift} {partner.name}: "
                "the point operations act on the sector only up to a phase "
                "(a projective representation, not provided)"
            )


# ----------------------------------------------------------------------------
# Irreps


def _irreps(operations, momentum, lattice_size) -> tuple[Irrep, ...]:
    from netket.utils.group import Identity, PGSymmetry, PointGroup

    group = PointGroup(
        [
            Identity() if op.name == "E" else PGSymmetry(op.matrix.astype(float))
            for op in operations
        ],
        ndim=2,
    )
    q_vector = _centred(momentum, lattice_size)
    # exp(+2 pi i q.t_g / L): character of the translation between the origins
    site_phases = np.array(
        [
            np.exp(2j * np.pi * np.sum(np.array(momentum) * op.shift / lattice_size))
            for op in operations
        ]
    )
    irreps = []
    for index, matrices in enumerate(group.irrep_matrices()):
        matrices = _fixed_rows(np.asarray(matrices, dtype=complex), operations)
        matrices.flags.writeable = False
        characters = np.trace(matrices, axis1=1, axis2=2)
        unnamed = f"rho{index}"  # a group without names: NetKet's index
        irreps.append(
            Irrep(
                name=_irrep_name(operations, characters, q_vector) or unnamed,
                site_name=_irrep_name(operations, characters * site_phases, q_vector)
                or unnamed,
                dimension=matrices.shape[-1],
                characters=tuple(_clean(c) for c in characters),
                matrices=matrices,
            )
        )
    return tuple(sorted(irreps, key=lambda irrep: (irrep.dimension, irrep.name)))


def _clean(value: complex) -> complex:
    """Round-off removed from a character (entries of order one)."""
    return complex(np.round(value.real, 12) + 0.0, np.round(value.imag, 12) + 0.0)


def _centred(momentum, lattice_size) -> np.ndarray:
    """q as a vector in (-L/2, L/2], to tell which mirror lines contain it."""
    return np.array(
        [q - L if q > L / 2 else q for q, L in zip(momentum, lattice_size, strict=True)]
    )


def _fixed_rows(matrices: np.ndarray, operations) -> np.ndarray:
    """D(g) in the basis of the first ROW_MIRRORS mirror that splits the space.

    NetKet returns a d > 1 irrep in whatever basis its eigensolver gives. Here
    row 0 is the +1 eigenvector of that mirror and row 1 the -1 one (d = 2 is
    the only d > 1 for subgroups of C4v); the phase of row j makes the first
    nonzero D_j0(g) real and positive. The diagonal D_ii, and so the
    projectors, depend only on the mirror.
    """
    d = matrices.shape[-1]
    if d == 1:
        return matrices
    names = [op.name for op in operations]
    for mirror in ROW_MIRRORS:
        if mirror not in names:
            continue
        values, vectors = np.linalg.eigh(matrices[names.index(mirror)])
        if np.min(np.diff(values)) < CHARACTER_TOLERANCE:
            continue  # degenerate: this mirror does not fix the rows
        basis = vectors[:, ::-1]  # eigenvalue +1 first
        rotated = np.einsum("ia,gij,jb->gab", basis.conj(), matrices, basis)
        for j in range(1, d):
            entries = rotated[:, j, 0]
            first = np.flatnonzero(np.abs(entries) > CHARACTER_TOLERANCE)[0]
            phase = entries[first] / abs(entries[first])
            rotated[:, j, :] *= np.conj(phase)
            rotated[:, :, j] *= phase
        return rotated
    raise LittleGroupError(
        f"no mirror of {names} fixes the rows of an irrep of dimension {d}"
    )


def _irrep_name(operations, characters, q_vector) -> str | None:
    """Name of an irrep from its characters (module docstring); None if the
    group has no names here."""
    chi = {op.name: complex(c) for op, c in zip(operations, characters, strict=True)}
    group = point_group_name(chi)
    dimension = round(chi["E"].real)

    def even(name):
        return chi[name].real > 0

    if group == "C1":
        return "A"
    if group == "Cs":
        mirror = next(name for name in chi if name != "E")
        return "A'" if even(mirror) else "A''"
    if group == "C4v":
        if dimension == 2:
            return "E"
        return ("A" if even("C4") else "B") + ("1" if even("sigma_x") else "2")
    if group in ("C2v", "C2v(d)"):
        mirrors = [op for op in operations if op.name in MIRRORS]
        if even("C2"):
            return "A1" if even(mirrors[0].name) else "A2"
        along_q = next(
            (op for op in mirrors if np.array_equal(op.matrix @ q_vector, q_vector)),
            mirrors[0],
        )
        return "B1" if even(along_q.name) else "B2"
    if group == "C2":
        return "A" if even("C2") else "B"
    return None


# ----------------------------------------------------------------------------
# Catalog


def star_representatives(lattice_size, operations=None) -> tuple[tuple[int, int], ...]:
    """One momentum per star: 0 <= q_x <= q_y <= L/2 for the whole C4v.

    For a smaller point group, the representative is still in the quadrant
    q <= L/2 and has q_x <= q_y when the star allows it.
    """
    lattice_size = tuple(int(n) for n in lattice_size)
    if operations is None:
        operations = wrapper_point_operations(lattice_size)

    def key(q):
        in_quadrant = all(c <= L // 2 for c, L in zip(q, lattice_size, strict=True))
        return (not in_quadrant, q[1] > q[0], q[0], q[1])

    seen, representatives = set(), []
    for momentum in itertools.product(*map(range, lattice_size)):
        if momentum in seen:
            continue
        star = _star(momentum, operations, lattice_size)
        seen.update(star)
        representatives.append(min(star, key=key))
    return tuple(sorted(representatives, key=lambda q: (q[0], q[1])))


def irrep_catalog(lattice_size, *, operations=None, spin_flip=True) -> Catalog:
    """Little group and irreps of one momentum per star.

    Args:
        lattice_size: (L, L).
        operations: The point group (default: the C4v wrapper's 8 operations).
        spin_flip: Whether the spin flip is a symmetry: then every (q, rho)
            comes with both parities z2 = 0, 1 (the flip commutes with every
            site permutation).
    """
    lattice_size = tuple(int(n) for n in lattice_size)
    if operations is None:
        operations = wrapper_point_operations(lattice_size)
    operations = tuple(operations)
    return Catalog(
        lattice_size=lattice_size,
        operations=operations,
        parities=(0, 1) if spin_flip else (None,),
        little_groups=tuple(
            little_group(lattice_size, q, operations=operations)
            for q in star_representatives(lattice_size, operations)
        ),
    )
