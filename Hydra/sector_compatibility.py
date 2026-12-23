"""
Compatibility of the symmetry sectors of a simulation, checked before any GPU
work: at the start of VMC_simulation.py and in validate_configs.py.

Every stage of a Hydra evolution projects onto a sector (StageSector): a
momentum q (Sequivariant at the root of the template or the Traslation
wrapper; exact, or only modulo the stride of a backbone without coset), a
spin-flip parity z2 (Z2 wrapper) and an irrep of the point group (C4v
wrapper). Two rules:

(a) Point group and momentum. Every operation of an active point-group
    wrapper keeps the momentum of its stage, i.e. it is in the little group
    G_q (Hydra/little_groups.py, checked on the wrapper's own permutations).
    Otherwise the wrapper adds states of the other momenta of the star of q
    and the result is no momentum eigenstate. The C4v wrapper is accepted at
    q = (0, 0) and (L/2, L/2) and refused at (L/2, 0) (little group C2v). At
    M = (L/2, L/2) the irrep keeps the wrapper's name, another one with the
    origin on a site (little_groups.py, Irrep.site_name).
(b) Warm starts into a point-group projection. A stage with a point-group
    irrep that loads weights, from an earlier stage ("load") or from another
    run (load_model, "stageX<i>" in stage0), must load them from a stage whose
    sector contains its own: the same (q, z2), or fewer conditions (no
    momentum, or the same momentum only modulo a larger stride; no parity).
    The wrappers then project the trained state onto the stage's sector, as in
    a schedule that projects onto the point group first and adds the coset
    and the spin flip later (noted). If the source had a point-group irrep, it
    must be the same. A warm start without a point group may change (q, z2)
    (the siblings of a stride class start from their representative), so that
    is only noted; dropping the point-group projection of the source is
    warned.
(c) ContrastCap. Its anchor psi(Neel) must not vanish by symmetry in the sector
    of its stage, and bound "symmetric" needs the trivial sector: the rule of
    the wrapper itself (Symm/ContrastCap.sector_problem), checked here from
    the configuration instead of when the network is first traced.
(d) Real. psi + psi* holds momenta q and -q: with a momentum projection it
    needs q = -q (modulo L/s for a stride s), i.e. 2 q = 0, e.g. (0, 0),
    (L/2, 0) or (L/2, L/2).
(e) Symmetries of H. Every symmetry a stage projects onto (translations by its
    stride, the spin flip, the operations of the point-group wrapper) must
    commute with H, as the coupling model declares it at every point of the
    sweep (CouplingModel.is_symmetric_under, is_spin_flip_symmetric): no
    momentum with open boundaries, no C4v with anisotropic couplings, no Z2
    with a longitudinal field. A model without a declaration is assumed to
    have them all, with a warning.
(f) Pairing heads. BackflowPairingHead pairs every up spin with a down spin:
    psi = 0 outside Sz = 0, so a run with it needs config0 sz_total = 0
    (otherwise the sampler sits on configurations of zero amplitude).

Momenta are compared as fractions of the lattice, q / L (modulo 1/s for a
stride s), so a source of another size is compared by its physical momentum.
"""

from __future__ import annotations

import glob
import json
import os
import re
from dataclasses import dataclass, field
from fractions import Fraction

from Hydra.exact_diagonalization import stage_sectors, stage_symm_wrappers
from Hydra.little_groups import (
    POINT_OPERATION_NAMES,
    LittleGroupError,
    little_group,
    momentum_problem,
    point_group_name,
    translation_permutation,
    wrapper_point_operations,
)

__all__ = [
    "IncompatibleSectorsError",
    "SectorReport",
    "SourceSectorError",
    "StageSector",
    "check_sector_compatibility",
    "load_source_sector",
    "require_compatible_sectors",
    "stage_point_sectors",
]


class IncompatibleSectorsError(ValueError):
    """The sectors of a simulation do not fit together (rules (a) and (b))."""


class SourceSectorError(ValueError):
    """The sector of a warm-start source cannot be told from what it saved."""


@dataclass(frozen=True)
class StageSector:
    """The sector one stage projects onto.

    Attributes:
        stage: "stage<k>".
        lattice_size: (L_y, L_x).
        momentum: (q_y, q_x) on the full lattice, None without a translation
            projection.
        stride: (s_y, s_x): the translations that fix the momentum are those
            by multiples of it; (1, 1) is an exact momentum.
        z2: 0 even, 1 odd, None without the Z2 wrapper.
        point_irrep: Irrep of the point-group wrapper, None without it.
        point_operations: Names of the wrapper's operations (all of C4v, or
            the subgroup of an autoregressive ARC4v); () without it.
        point_momentum: The C4v wrapper's "momentum" (it projects onto an irrep
            of the little group of that momentum), None for the full C4v.
        contrast_cap_bound: "symmetric" or "upper" with ContrastCap, else None.
        real: Whether the Real wrapper (psi + psi*) is on.
    """

    stage: str
    lattice_size: tuple[int, int]
    momentum: tuple[int, int] | None
    stride: tuple[int, int]
    z2: int | None
    point_irrep: str | None
    point_operations: tuple[str, ...]
    contrast_cap_bound: str | None = None
    real: bool = False
    point_momentum: tuple[int, int] | None = None

    @property
    def translation_key(self):
        """(q / L modulo 1/s, stride): the physical momentum, size-independent."""
        if self.momentum is None:
            return None
        return (
            tuple(
                Fraction(q % (L // s), L)
                for q, L, s in zip(
                    self.momentum, self.lattice_size, self.stride, strict=True
                )
            ),
            self.stride,
        )

    def same_translations_and_parity(self, other: StageSector) -> bool:
        return (self.translation_key, self.z2) == (other.translation_key, other.z2)

    def lies_in(self, other: StageSector) -> bool:
        """Whether this sector is inside `other`'s: every translation and parity
        condition of `other` holds here (equal sectors lie in each other)."""
        return self._translations_lie_in(other) and other.z2 in (None, self.z2)

    def _translations_lie_in(self, other: StageSector) -> bool:
        """Every translation `other` fixes (the multiples of its stride) is fixed
        here with the same phase exp(2 pi i q . t / L)."""
        if other.momentum is None:
            return True
        if self.momentum is None:
            return False
        if any(
            s_other % s for s_other, s in zip(other.stride, self.stride, strict=True)
        ):
            return False  # other fixes a translation that this sector leaves free
        return all(
            (Fraction(q * s, L) - Fraction(q_other * s, L_other)).denominator == 1
            for q, L, q_other, L_other, s in zip(
                self.momentum,
                self.lattice_size,
                other.momentum,
                other.lattice_size,
                other.stride,
                strict=True,
            )
        )

    def label(self) -> str:
        """Readable sector, e.g. 'q=(2, 2) z2=0 C4v:A1'."""
        parts = []
        if self.momentum is not None:
            stride = "" if self.stride == (1, 1) else f" mod stride {self.stride}"
            parts.append(f"q={self.momentum}{stride}")
        if self.z2 is not None:
            parts.append(f"z2={self.z2}")
        if self.point_irrep is not None:
            group = point_group_name(self.point_operations)
            parts.append(f"{group}:{self.point_irrep}")
        return " ".join(parts) or "no symmetry projection"


@dataclass
class SectorReport:
    """Findings of the checks: (where, message) errors and warnings; notes."""

    errors: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    notes: list = field(default_factory=list)


# ----------------------------------------------------------------------------
# Sectors of the stages


def stage_point_sectors(config_nn, lattice_size) -> list[StageSector]:
    """The sector of every stage of the selected evolution, point group included.

    Momentum, Z2 and the point group come from exact_diagonalization.stage_sectors,
    the same reading as the ED reference ("C4v" or "C4v[<subgroup>]" of ARC4v).
    """
    from Hydra.NN.ARNN.Symm.ARSymm import C4V_SUBGROUPS

    lattice_size = tuple(int(n) for n in lattice_size)
    sectors = []
    for (stage, _, symm_wrapper), (symmetries, irrep) in zip(
        stage_symm_wrappers(config_nn),
        stage_sectors(config_nn, lattice_size),
        strict=True,
    ):
        names = [s.split("^")[0] for s in symmetries]
        strides = {
            s.split("^")[0]: int(s.split("^")[1]) if "^" in s else 1 for s in symmetries
        }
        labels = list(irrep)
        momentum, stride = None, (1, 1)
        if "Tx" in names:
            # irrep starts with (q_y, q_x); on the output grid of a stride s it is
            # the momentum modulo L/s (T_s has the phase exp(2 pi i q s / L))
            stride = (strides["Ty"], strides["Tx"])
            momentum = tuple(int(labels.pop(0)) % L for L in lattice_size)
        z2 = int(labels.pop(0)) if "Z2" in names else None
        if symm_wrapper.get("Z2", {}).get("symm_modulus"):
            z2 = None  # only the modulus is symmetrized: no parity eigenstate

        point_irrep, point_operations, point_momentum = None, (), None
        point = [name for name in names if name.startswith("C4v")]
        if point:
            point_irrep = labels.pop(0)
            subgroup = point[0][4:-1] or "C4v"  # "C4v[Cs]" -> "Cs"
            if subgroup not in C4V_SUBGROUPS:
                raise IncompatibleSectorsError(
                    f"{stage}: ARC4v subgroup {subgroup!r}, expected one of "
                    f"{sorted(C4V_SUBGROUPS)}"
                )
            point_operations = tuple(
                POINT_OPERATION_NAMES[i] for i in C4V_SUBGROUPS[subgroup]
            )
            if symm_wrapper.get("C4v", {}).get("momentum") is not None:
                point_momentum = tuple(
                    int(q) % L
                    for q, L in zip(
                        symm_wrapper["C4v"]["momentum"], lattice_size, strict=True
                    )
                )
        contrast_cap = symm_wrapper.get("ContrastCap", {})
        sectors.append(
            StageSector(
                stage=stage,
                lattice_size=lattice_size,
                momentum=momentum,
                stride=stride,
                z2=z2,
                point_irrep=point_irrep,
                point_operations=point_operations,
                point_momentum=point_momentum,
                contrast_cap_bound=contrast_cap.get("bound", "symmetric")
                if contrast_cap.get("on")
                else None,
                real=bool(symm_wrapper.get("Real", {}).get("on")),
            )
        )
    return sectors


# ----------------------------------------------------------------------------
# Rules


def check_sector_compatibility(
    config_nn, lattice_size, *, check_sources=True, models=None, sz_total=None
) -> SectorReport:
    """The rules of the module docstring on every stage; every finding at once.

    Args:
        config_nn: config2 + config3 (Configs.nn).
        lattice_size: (L_y, L_x) of the run.
        check_sources: Read the sector of the load_model sources (False for
            configurations of another machine: their paths are not here).
        models: The coupling models of every point of the sweep
            (ModelFactory.coupling_models) for rule (e); None skips it.
        sz_total: config0 sz_total for rule (f) (None: no Sz constraint).
    """
    report = SectorReport()
    _check_pairing_sz(config_nn, sz_total, report)
    sectors = stage_point_sectors(config_nn, lattice_size)
    declared = models is not None and _declares_symmetries(models, report)
    for sector in sectors:
        if declared:
            _check_model_symmetries(sector, models, report)
        _check_point_group(sector, report)
        _check_contrast_cap(sector, report)
        _check_real(sector, report)
    by_name = {sector.stage: sector for sector in sectors}
    for index, (stage, stage_config, _) in enumerate(stage_symm_wrappers(config_nn)):
        for origin in _load_origins(config_nn, index, stage_config):
            if origin.startswith("stageX"):
                source = _external_source(
                    config_nn, origin, stage, report, check_sources
                )
            else:
                source = by_name.get(origin)
            if source is not None:
                _check_warm_start(by_name[stage], source, origin, report)
    return report


def require_compatible_sectors(
    config_nn, lattice_size, models=None, sz_total=None
) -> SectorReport:
    """check_sector_compatibility for a run: prints warnings and notes, raises on errors.

    Raises:
        IncompatibleSectorsError: Listing every error.
    """
    report = check_sector_compatibility(
        config_nn, lattice_size, models=models, sz_total=sz_total
    )
    for line in report.notes:
        print(f"Sectors: {line}")
    for where, message in report.warnings:
        print(f"Sectors WARNING {where}: {message}")
    if report.errors:
        lines = "\n".join(f"  {where}: {message}" for where, message in report.errors)
        raise IncompatibleSectorsError(
            f"incompatible symmetry sectors on the lattice {tuple(lattice_size)} "
            f"(validate_configs.py reports them before a launch):\n{lines}"
        )
    return report


PAIRING_HEADS = ("BackflowPairingHead",)


def _check_pairing_sz(config_nn, sz_total, report: SectorReport):
    """Rule (f): a pairing head needs sz_total = 0."""
    if sz_total == 0:
        return
    for stage, stage_config, _ in stage_symm_wrappers(config_nn):
        heads = sorted(set(PAIRING_HEADS) & _template_modules(stage_config["template"]))
        if heads:
            report.errors.append(
                (
                    stage,
                    f"{heads[0]} is zero outside Sz = 0, but config0 sz_total is "
                    f"{sz_total}: set it to 0",
                )
            )


def _template_modules(template) -> set[str]:
    """Module names of a stage template (the keys holding a dict, without the
    "_<suffix>" that repeats a module)."""
    names = set()
    for key, value in template.items():
        if isinstance(value, dict):
            names.add(key.split("_")[0])
            names |= _template_modules(value)
    return names


def _check_point_group(sector: StageSector, report: SectorReport):
    """Rule (a): the point-group wrapper keeps the momentum of its stage."""
    if sector.point_irrep is None:
        return
    if sector.point_momentum is not None:
        _check_little_group(sector, report)
        return
    from Hydra.NN.NN.Symm.C4v import C4V_IRREPS

    where = sector.stage
    if sector.point_irrep not in C4V_IRREPS:
        report.errors.append(
            (
                where,
                f"C4v irrep {sector.point_irrep!r}: the wrapper projects onto "
                f"the one-dimensional irreps {sorted(C4V_IRREPS)}",
            )
        )
    L_y, L_x = sector.lattice_size
    if L_y != L_x or L_y < 3:
        report.errors.append(
            (where, f"the C4v wrapper needs a square lattice, L >= 3; got {L_y}x{L_x}")
        )
        return
    if sector.momentum is None:
        return  # no momentum to keep: a projection of the whole space
    problem = momentum_problem(
        sector.lattice_size,
        sector.momentum,
        sector.point_operations,
        stride=sector.stride,
    )
    if problem is not None:
        report.errors.append(
            (where, f"the C4v wrapper ({sector.point_irrep}) {problem}")
        )


def _check_little_group(sector: StageSector, report: SectorReport):
    """Rule (a) for a C4v wrapper with "momentum": it projects onto an irrep of
    the little group of that momentum, which must be the stage's (exact)."""
    where = sector.stage
    if sector.momentum is None or sector.stride != (1, 1):
        report.errors.append(
            (
                where,
                f"the C4v wrapper with momentum {sector.point_momentum} needs an "
                "exact momentum projection (Sequivariant with its coset)",
            )
        )
        return
    if sector.point_momentum != sector.momentum:
        report.errors.append(
            (
                where,
                f"the C4v wrapper momentum {sector.point_momentum} is not the "
                f"stage momentum {sector.momentum}",
            )
        )
        return
    try:
        little_group(sector.lattice_size, sector.momentum).irrep(sector.point_irrep)
    except LittleGroupError as error:
        report.errors.append((where, f"the C4v wrapper: {error}"))


def _declares_symmetries(models, report) -> bool:
    """Whether every model declares the symmetries of its H; warns if not."""
    methods = ("is_symmetric_under", "is_spin_flip_symmetric")
    if all(hasattr(model, method) for model in models for method in methods):
        return True
    report.warnings.append(
        (
            "model",
            "the coupling model declares no symmetries of H: every projection "
            "is assumed to be one of its symmetries",
        )
    )
    return False


def _check_model_symmetries(sector: StageSector, models, report: SectorReport):
    """Rule (e): the symmetries the stage projects onto commute with H."""
    needed = {}
    if sector.momentum is not None:
        for shift in ((sector.stride[0], 0), (0, sector.stride[1])):
            needed[f"T{shift}"] = translation_permutation(sector.lattice_size, shift)
    if sector.point_operations and len(set(sector.lattice_size)) == 1:
        for op in wrapper_point_operations(sector.lattice_size):
            if op.name in sector.point_operations:
                needed[op.name] = op.permutation
    broken = [
        name
        for name, permutation in needed.items()
        if not all(model.is_symmetric_under(permutation) for model in models)
    ]
    if sector.z2 is not None and not all(
        model.is_spin_flip_symmetric() for model in models
    ):
        broken.append("Z2")
    if broken:
        report.errors.append(
            (
                sector.stage,
                f"{sector.label()} needs {', '.join(broken)}, which do not commute "
                "with H as the coupling model declares it (open boundaries, a site "
                "order other than the grid's, anisotropic couplings or a field); "
                "project only onto symmetries of H",
            )
        )


def _check_contrast_cap(sector: StageSector, report: SectorReport):
    """Rule (c): the ContrastCap rule on the sector of its stage."""
    if sector.contrast_cap_bound is None:
        return
    from Hydra.NN.NN.Symm.ContrastCap import WrappedSector, sector_problem

    wrapped = WrappedSector(
        momentum=sector.momentum,
        z2_parity=None if sector.z2 is None else (1 if sector.z2 == 0 else -1),
        c4v_irrep=sector.point_irrep,
    )
    problem = sector_problem(sector.lattice_size, wrapped, sector.contrast_cap_bound)
    if problem is not None:
        report.errors.append((sector.stage, f"ContrastCap: {problem}"))


def _check_real(sector: StageSector, report: SectorReport):
    """Rule (d): psi + psi* keeps the momentum only if q = -q."""
    if not sector.real or sector.momentum is None:
        return
    periods = [L // s for L, s in zip(sector.lattice_size, sector.stride, strict=True)]
    if any(2 * q % period for q, period in zip(sector.momentum, periods, strict=True)):
        modulo = (
            "" if sector.stride == (1, 1) else f" (modulo the stride {sector.stride})"
        )
        report.errors.append(
            (
                sector.stage,
                f"the Real wrapper at momentum {sector.momentum}{modulo}: psi + psi* "
                "adds the momentum -q, so it needs q = -q (2 q = 0 mod L), e.g. "
                "(0, 0), (L/2, 0) or (L/2, L/2); use no Real wrapper here",
            )
        )


def _check_warm_start(destination, source, origin, report):
    """Rule (b) for one load of `destination` from `source` (stage or run)."""
    where = f"{destination.stage}, load from {origin}"
    same = destination.same_translations_and_parity(source)
    if destination.point_irrep is not None:
        if not destination.lies_in(source):
            report.errors.append(
                (
                    where,
                    f"the point-group projection {destination.label()} loads "
                    f"weights of {source.label()}: it must start from a state "
                    "of its own (q, z2), or of a sector that contains it, which "
                    "it then projects; load a stage or run of such a sector",
                )
            )
        elif source.point_irrep is not None and (
            source.point_irrep,
            source.point_operations,
        ) != (destination.point_irrep, destination.point_operations):
            report.errors.append(
                (
                    where,
                    f"{destination.label()} loads weights trained for "
                    f"{source.label()}: a state projected onto one point irrep "
                    "has no component in another; keep the source's irrep",
                )
            )
        elif not same:
            report.notes.append(
                f"{where}: {destination.label()} projects the state of the larger "
                f"sector {source.label()}"
            )
        return
    if source.point_irrep is not None:
        report.warnings.append(
            (
                where,
                f"{destination.label()} drops the point-group projection of "
                f"{source.label()}: the loaded weights were trained through it",
            )
        )
    elif not same:
        report.notes.append(
            f"{where}: warm start across sectors, {source.label()} -> "
            f"{destination.label()}"
        )


def _load_origins(config_nn, index, stage_config) -> list[str]:
    """Origins ("stageK", "stageX<i>") of the weights a stage loads (Hydra semantics)."""
    if index == 0:
        if not config_nn["load_model"].get("parameters"):
            return []
        load = stage_config.get("load", [])
    else:
        load = stage_config.get("load", [[f"stage{index - 1}", "A", "A"]])
    return [instruction[0] for instruction in load]


# Failures to read a load_model source (missing or partial files, malformed
# json, configurations of other code): its sector is then only warned about,
# never a reason to stop a run. SourceSectorError and JSONDecodeError are
# ValueErrors.
SOURCE_READ_ERRORS = (OSError, ValueError, KeyError, IndexError, TypeError)


def _external_source(config_nn, origin, stage, report, check_sources):
    """Sector of load_model.load_from[i] for "stageX<i>", or None (reported)."""
    where = f"{stage}, load from {origin}"
    if not check_sources:
        report.notes.append(
            f"{where}: sector of the source not checked (paths skipped)"
        )
        return None
    load_model = config_nn["load_model"]
    index = int(origin[len("stageX") :])
    try:
        path = load_model["load_from"][index]
        return load_source_sector(path, checkpoint=load_model.get("checkpoint", 0))
    except SOURCE_READ_ERRORS as exc:
        report.warnings.append(
            (where, f"sector of the source not checked: {type(exc).__name__}: {exc}")
        )
        return None


# ----------------------------------------------------------------------------
# Sources of load_model


def load_source_sector(path, *, checkpoint=0) -> StageSector:
    """The sector of the state a load_model.load_from entry holds.

    Read from the configuration saved with that run (<run folder>/config_files)
    and the stage the entry loads: the stage<k> of a keeper best path, the
    stage of the best state in a results json, the last stage of a best path
    without stage. A checkpoint can be of any stage: it is accepted when all
    the stages of that run have one sector.

    Raises:
        SourceSectorError: With the reason, when the sector cannot be told.
    """
    from Hydra.NN.Hydra import resolve_load_path

    try:
        resolved = resolve_load_path(path)
    except FileNotFoundError as exc:
        raise SourceSectorError(str(exc)) from exc
    configs = _saved_configs(_run_folder(resolved))
    config_nn = {**configs["config2"], **configs["config3"]}
    size = tuple(configs["config1"]["sizes"][0])
    try:
        sectors = stage_point_sectors(config_nn, size)
    except Exception as exc:  # a configuration of other code: reported, not fatal
        raise SourceSectorError(
            f"its configuration does not build here ({type(exc).__name__}: {exc})"
        ) from exc
    stage = _source_stage(resolved, checkpoint)
    if stage is not None:
        return sectors[stage]
    if len({_sector_without_stage(s) for s in sectors}) == 1:
        return sectors[-1]
    raise SourceSectorError(
        "a checkpoint can be of any stage, and the stages of that run have "
        f"different sectors ({', '.join(s.label() for s in sectors)})"
    )


def _sector_without_stage(sector):
    return (
        sector.translation_key,
        sector.z2,
        sector.point_irrep,
        sector.point_operations,
    )


def _run_folder(path) -> str:
    """The run folder (with config_files/) that holds a results json or orbax tree."""
    folder = os.path.abspath(path.rstrip("/"))
    if ".orbax" in folder:
        folder = folder[: folder.index(".orbax")]
    folder = os.path.dirname(folder)
    for _ in range(3):
        if os.path.isdir(os.path.join(folder, "config_files")):
            return folder
        folder = os.path.dirname(folder)
    raise SourceSectorError(f"no config_files/ folder next to {path}")


# Keys that tell the four configurations apart (validate_configs.REQUIRED).
_CONFIG_KEYS = {
    "config1": ("sizes", "CM"),
    "config2": ("selection", "load_model"),
    "config3": ("symm_wrapper", "storage"),
}


def _saved_configs(folder) -> dict:
    """config1, config2 and config3 saved in <folder>/config_files."""
    found = {}
    for path in sorted(glob.glob(os.path.join(folder, "config_files", "*.json"))):
        with open(path) as f:
            config = json.load(f)
        for name, keys in _CONFIG_KEYS.items():
            if isinstance(config, dict) and all(key in config for key in keys):
                found[name] = config
    missing = sorted(set(_CONFIG_KEYS) - set(found))
    if missing:
        raise SourceSectorError(f"{folder}/config_files lacks {missing}")
    return found


def _source_stage(resolved, checkpoint) -> int | None:
    """Index of the stage a source path loads (-1: the last), None if unknown."""
    if "_best.orbax" in resolved:
        match = re.search(r"_best\.orbax/[^/]+/stage(\d+)", resolved)
        return int(match.group(1)) if match else -1
    if ".orbax" in resolved or checkpoint:
        return None  # a checkpoint
    with open(resolved) as f:
        name = json.load(f).get("NN", {}).get("name", "")
    match = re.search(r"_stage(\d+)$", name)
    return int(match.group(1)) if match else -1
