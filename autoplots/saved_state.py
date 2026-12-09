"""
Load any state saved by a run (VMC_simulation.py) as a NetKet MCState.

A run is one UUID folder: config_files/ plus the orbax trees

    <prefix>_best.orbax/<mode>[/stage<k>]   BestIterKeeper bests (mode = best,
                                            best_energy, best_vscore)
    <prefix>_checkpoint.orbax/<epoch>       periodic checkpoints
    <prefix>_vstate_parameters.orbax        final state (finished runs only)

A state is named by a spec:

    best | best_energy | best_vscore        keeper best of the last saved stage
    best_energy:stage0                      keeper best of one stage
    checkpoint:3500                         checkpoint at epoch 3500
    final                                   final state of a finished run

The network is rebuilt from config_files/ (not from the results JSON), so
unfinished runs load too. Each stage of a Hydra evolution may change the
architecture or the symmetry wrappers; the state is loaded into the stage it
was saved in (its metrics metadata, else the stage<k> folder, else the last
stage).

    from autoplots.saved_state import list_states, load_saved_state
    run = load_saved_state(run_folder, "best_energy", n_samples=4096)
    run.vstate, run.hamiltonian, run.size
"""

import copy
import glob
import json
import os
import re
from dataclasses import dataclass

BEST_MODES = ("best", "best_energy", "best_vscore")
CONFIG_FILES = (
    "config0.json",
    "config1_CM.json",
    "config2_Hydra.json",
    "config3_Hydra_NN.json",
)
MEASURES_FOLDER = "measures"
THERMALIZATION_SWEEPS = 20  # chains come from the run: a few sweeps re-equilibrate them


class SavedStateError(ValueError):
    """A run folder or a state spec that cannot be loaded."""


@dataclass(frozen=True)
class StateSpec:
    kind: str  # one of BEST_MODES, "checkpoint" or "final"
    stage: int | None = None  # keeper bests only; None = last saved stage
    epoch: int | None = None  # checkpoints only

    @property
    def tag(self):
        """Short name for output files, e.g. best_energy_stage1, checkpoint_3500."""
        if self.kind == "checkpoint":
            return f"checkpoint_{self.epoch}"
        return self.kind if self.stage is None else f"{self.kind}_stage{self.stage}"


def parse_state_spec(spec):
    kind, _, arg = spec.partition(":")
    if kind in BEST_MODES:
        if not arg:
            return StateSpec(kind)
        match = re.fullmatch(r"stage(\d+)", arg)
        if match:
            return StateSpec(kind, stage=int(match.group(1)))
    elif kind == "checkpoint" and arg.isdigit():
        return StateSpec(kind, epoch=int(arg))
    elif kind == "final" and not arg:
        return StateSpec(kind)
    raise SavedStateError(
        f"state spec {spec!r} not understood: use one of {', '.join(BEST_MODES)} "
        "(optionally ':stage<k>'), 'checkpoint:<epoch>' or 'final'"
    )


@dataclass
class LoadedState:
    vstate: object  # netket MCState
    hamiltonian: object  # netket operator, in the units of config1 (S_operators)
    size: tuple
    stage: int
    folder: str  # orbax folder the state was read from
    run_folder: str
    spec: StateSpec


def add_state_arguments(parser, *, samples=True):
    """CLI options shared by the per-state measurement scripts."""
    parser.add_argument("run", help="run folder (the UUID folder with config_files/)")
    parser.add_argument(
        "--state",
        default="best",
        help="best | best_energy | best_vscore [:stage<k>] | checkpoint:<epoch> "
        "| final (default: best)",
    )
    parser.add_argument(
        "--list", action="store_true", help="list the saved states and exit"
    )
    parser.add_argument("--out", help="output folder (default: <run>/measures/<state>)")
    if samples:
        parser.add_argument("--samples", type=int, help="default: the run's")
        parser.add_argument("--chunk", type=int, help="default: the run's chunk_vstate")
        parser.add_argument("--chains", type=int, help="default: the run's")
        parser.add_argument("--seed", type=int, default=0)


def resolve_cli_state(args):
    """(StateSpec, output folder) from add_state_arguments options; prints the
    saved states and exits for --list."""
    if args.list:
        print("\n".join(list_states(args.run)))
        raise SystemExit(0)
    spec = parse_state_spec(args.state)
    out = args.out or os.path.join(args.run, MEASURES_FOLDER, spec.tag)
    os.makedirs(out, exist_ok=True)
    return spec, out


def write_summary(out, name, summary):
    """<out>/<name>.json with the scalars of one measurement."""
    path = os.path.join(out, name + ".json")
    with open(path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"{name}: {path}")
    return path


def list_states(run_folder):
    """Specs of every state saved in the run, in a stable order."""
    specs = []
    best_root = _single(run_folder, "*_best.orbax", required=False)
    if best_root:
        for mode in BEST_MODES:
            mode_dir = os.path.join(best_root, mode)
            if not os.path.isdir(mode_dir):
                continue
            stages = _stage_dirs(mode_dir)
            specs += [f"{mode}:stage{k}" for k in stages] if stages else [mode]
    ckpt_root = _single(run_folder, "*_checkpoint.orbax", required=False)
    if ckpt_root:
        epochs = sorted(int(d) for d in os.listdir(ckpt_root) if d.isdigit())
        specs += [f"checkpoint:{e}" for e in epochs]
    if _single(run_folder, "*_vstate_parameters.orbax", required=False):
        specs.append("final")
    return specs


def load_saved_state(
    run_folder, spec, *, n_samples=None, chunk_size=None, n_chains=None
):
    """
    The state `spec` (str or StateSpec) of the run as an MCState with the
    run's sampler, chains thermalized from (the first n_chains of) the saved
    ones. Defaults are the run's: n_samples, chunk_vstate and all its chains
    (fewer chains fit small devices, e.g. CPU tests).
    """
    import jax
    import netket as nk
    import numpy as np

    from CouplingModel import ModelFactory
    from Hydra.NN.Hydra import Hydra
    from Hydra.NN.precision import set_matmul_precision, set_network_dtype
    from Hydra.NN.utils import load_pytree
    from Hydra.sampler.sampler import SamplerFactory, resolve_sampler_setup
    from VMC_simulation import Configs, make_vstate

    spec = parse_state_spec(spec) if isinstance(spec, str) else spec
    run_folder = os.path.abspath(run_folder)
    cfg = _load_configs(run_folder, Configs)
    size = tuple(_single_size(cfg.cm))
    params_path, sampler_path = state_paths(run_folder, spec)
    folder = os.path.dirname(params_path)
    stage = _stage_of(folder, spec, n_stages=len(cfg.nn[cfg.nn_name]))

    set_network_dtype(cfg.sim.get("network_dtype", "float64"))
    set_matmul_precision(cfg.sim.get("matmul_precision", "highest"))
    N = int(np.prod(size))
    hi = nk.hilbert.Spin(s=1 / 2, N=N, total_sz=cfg.sim["sz_total"])
    factory = ModelFactory(size, cfg.cm)
    points = list(factory.get_params())
    if len(points) != 1:
        raise SavedStateError(
            f"{run_folder}: config1 has {len(points)} parameter points; "
            "loading supports runs with exactly one"
        )
    cm_model = factory.get_model()
    hamiltonian = cm_model.cm.build_hamiltonian(hi, S_operators=cfg.cm["S_operators"])

    hydra = Hydra(cfg.nn, lattice_size=size, hilbert=hi)
    for _ in range(stage):
        hydra.arch_evol(None)

    sampler_data = load_pytree(sampler_path)
    n_saved = sampler_data["σ"].shape[0]  # from the run's device count
    n_chains = min(n_chains or n_saved, n_saved)
    sampler_setup = resolve_sampler_setup(
        _with_chains_per_rank(cfg.sim["sampler"], n_chains // jax.device_count())
    )
    sampler = SamplerFactory(sampler_setup, cm_model=cm_model).get_sampler(hi)
    n_samples = n_samples or (n_chains * sampler_setup["n_samples_per_chain"])
    vstate = make_vstate(
        sampler, hydra.model, sampler_setup, n_samples, jax.random.key(0)
    )
    vstate.chunk_size = chunk_size or sampler_setup["chunk_vstate"]
    _set_parameters(vstate, load_pytree(params_path), folder)
    vstate.sampler_state = vstate.sampler_state.replace(
        σ=jax.numpy.asarray(sampler_data["σ"])[: vstate.sampler.n_chains]
    )
    vstate.sample(n_discard_per_chain=THERMALIZATION_SWEEPS)
    return LoadedState(vstate, hamiltonian, size, stage, folder, run_folder, spec)


def state_paths(run_folder, spec):
    """(parameters, sampler_state) orbax paths of the state."""
    if spec.kind == "final":
        return (
            _single(run_folder, "*_vstate_parameters.orbax"),
            _single(run_folder, "*_vstate_sampler_state.orbax"),
        )
    if spec.kind == "checkpoint":
        folder = os.path.join(
            _single(run_folder, "*_checkpoint.orbax"), str(spec.epoch)
        )
    else:
        mode_dir = os.path.join(_single(run_folder, "*_best.orbax"), spec.kind)
        stages = _stage_dirs(mode_dir) if os.path.isdir(mode_dir) else []
        if spec.stage is not None:
            folder = os.path.join(mode_dir, f"stage{spec.stage}")
        elif stages:
            folder = os.path.join(mode_dir, f"stage{stages[-1]}")
        else:
            folder = mode_dir
    if not os.path.isdir(os.path.join(folder, "parameters")):
        raise SavedStateError(
            f"no saved state {spec.tag} in {run_folder}; "
            f"saved: {', '.join(list_states(run_folder)) or 'none'}"
        )
    return os.path.join(folder, "parameters"), os.path.join(folder, "sampler_state")


def _with_chains_per_rank(sampler_config, n_chains_per_rank):
    """Copy of config0 "sampler" with n_chains_per_rank set wherever it is
    defined (general block and the selected sampler's block, which wins)."""
    config = copy.deepcopy(sampler_config)
    selected = config.get(config["selection"]) or {}
    for block in (config, selected):
        block["n_chains_per_rank"] = n_chains_per_rank
    return config


def _stage_of(folder, spec, n_stages):
    meta_path = os.path.join(folder, "metrics", "metadata")
    if os.path.isfile(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
        if "stage" in meta:
            return int(meta["stage"])
    match = re.search(r"stage(\d+)$", folder)  # keeper layout <mode>/stage<k>
    if match:
        return int(match.group(1))
    if spec.kind == "checkpoint" and n_stages > 1:  # old checkpoints, no metadata
        raise SavedStateError(
            f"{folder}: checkpoint without stage metadata in a {n_stages}-stage "
            "run; its stage cannot be told"
        )
    return n_stages - 1


def _set_parameters(vstate, parameters, folder):
    import jax

    expected = jax.tree_util.tree_structure(vstate.parameters)
    found = jax.tree_util.tree_structure(parameters)
    if expected != found:
        raise SavedStateError(
            f"{folder}: the saved parameters do not fit the network rebuilt "
            "from config_files/ (wrong stage or edited configs)"
        )
    vstate.parameters = parameters


def _load_configs(run_folder, configs_cls):
    paths = [os.path.join(run_folder, "config_files", name) for name in CONFIG_FILES]
    missing = [p for p in paths if not os.path.isfile(p)]
    if missing:
        raise SavedStateError(f"{run_folder} is not a run folder: missing {missing}")
    dicts = []
    for path in paths:
        with open(path) as f:
            dicts.append(json.load(f))
    return configs_cls(paths, *dicts)


def _single_size(cm_config):
    sizes = cm_config["sizes"]
    if len(sizes) != 1:
        raise SavedStateError(f"config1 lists {len(sizes)} sizes; expected one")
    return sizes[0]


def _single(run_folder, pattern, required=True):
    found = sorted(glob.glob(os.path.join(run_folder, pattern)))
    if len(found) > 1:
        raise SavedStateError(f"{run_folder}: several {pattern}: {found}")
    if not found and required:
        raise SavedStateError(f"{run_folder}: no {pattern}")
    return found[0] if found else None


def _stage_dirs(mode_dir):
    return sorted(
        int(d[5:])
        for d in os.listdir(mode_dir)
        if re.fullmatch(r"stage\d+", d) and os.path.isdir(os.path.join(mode_dir, d))
    )
