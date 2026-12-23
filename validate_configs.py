#!/home/ihuarte/Escritorio/Ivan/NNs/.venv/bin/python
"""
Check the four JSON of a simulation before launching it, on CPU, and report
every problem at once (exit code 1 if there is an error).

    ./validate_configs.py -c config0.json -c config1_CM.json \\
        -c config2_Hydra.json -c config3_Hydra_NN.json
    ./validate_configs.py -c ... --devices 2 --skip-paths    # configs for a cluster

Only what the run uses is checked: the "selection" of each block. The other
entries of the JSON are personal and never reported.

1. Structure: the keys VMC_simulation reads and selections that exist.
2. Consistency: network dtype and matmul precision (float32 needs "highest"),
   samples per device and chunk_vstate, keeper modes, warm-start sources,
   unknown keys in the callback block (warnings), and the symmetry sectors
   of every stage and warm start (Hydra/sector_compatibility.py).
3. Dry run of the setup of every size: network, parameters, callbacks,
   schedule, optimizer and driver of every period, every stage change and
   the warm start. No sampling, no training, no exact diagonalization.
"""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")  # before jax is imported

import argparse
import json
import sys
import tempfile
import traceback

import jax
import netket as nk
import numpy as np

import VMC_simulation as simulation
from CouplingModel import ModelFactory
from Hydra.callback import Callback
from Hydra.callback.BestIterKeeper.BestIterKeeper import check_modes
from Hydra.NN.Hydra import Hydra, resolve_load_path
from Hydra.NN.precision import (
    DTYPES,
    MATMUL_PRECISIONS,
    set_matmul_precision,
    set_network_dtype,
)
from Hydra.sampler.sampler import SamplerFactory, resolve_sampler_setup
from Hydra.schedule.schedule import Schedule
from Hydra.sector_compatibility import check_sector_compatibility
from Hydra.VMC import VMCBuilder

NAMES = ("config0", "config1", "config2", "config3")
REQUIRED = {
    "config0": (
        "write_folder_sim",
        "sz_total",
        "callback",
        "sampler",
        "optimizer",
        "VMC",
        "schedule",
    ),
    "config1": ("mode", "sizes", "S_operators", "CM"),
    "config2": ("selection", "load_model"),
    "config3": ("print_arch", "symm_wrapper", "storage"),
}
# Keys read by Hydra/callback/__init__.py (a test keeps these sets in sync)
CALLBACK_KEYS = {
    "keeper",
    "keeper_setup",
    "energy_plot",
    "energy_plot_setup",
    "modphase",
    "modphase_setup",
    "sanity",
    "sanity_setup",
    "leaves_gradient",
    "leaves_gradient_setup",
    "checkpoint",
    "checkpoint_setup",
    "timer",
    "timer_setup",
}
KEEPER_SETUP_KEYS = {
    "mode",
    "baseline",
    "orbax",
    "save_every",
    "start_fraction",
    "vscore_max",
    "variance_rel_max",
    "variance_window",
    "best_setup",
    "recover",
    "pareto_size",
}
LOAD_MODEL_KEYS = ("parameters", "sampler", "checkpoint", "load_from")


class Report:
    """Errors and warnings, each with the place of the configuration it refers to."""

    def __init__(self):
        self.errors, self.warnings, self.notes = [], [], []

    def error(self, where, message):
        self.errors.append(f"{where}: {message}")

    def warning(self, where, message):
        self.warnings.append(f"{where}: {message}")

    def print(self):
        for line in self.notes:
            print(f"  {line}")
        for line in self.warnings:
            print(f"WARNING {line}")
        for line in self.errors:
            print(f"ERROR   {line}")
        if self.errors:
            print(f"{len(self.errors)} error(s): fix them before launching.")
        else:
            print(f"OK ({len(self.warnings)} warning(s)).")


# ----------------------------------------------------------------------------
# 1-2. Structure and consistency


def check_structure(cfg, report):
    """Required keys and selections; False if the rest cannot be checked."""
    complete = True
    for name, config in zip(NAMES, cfg.as_list):
        for key in REQUIRED[name]:
            if key not in config:
                report.error(name, f"missing key {key!r}")
                complete = False
    if not complete:
        return False
    selections = [
        ("config0.sampler", cfg.sim["sampler"]),
        ("config0.VMC", cfg.sim["VMC"]),
        ("config1.CM", cfg.cm["CM"]),
        ("config2", cfg.hydra),
    ]
    for where, block in selections:
        selection = block.get("selection")
        if selection not in block or not isinstance(block[selection], dict):
            report.error(where, f"selection {selection!r} has no entry in this block")
            complete = False
    if complete and "template" not in cfg.hydra[cfg.nn_name].get("stage0", {}):
        report.error(f"config2.{cfg.nn_name}", "stage0 needs a 'template'")
        complete = False
    for key in LOAD_MODEL_KEYS:
        if key not in cfg.hydra["load_model"]:
            report.error("config2.load_model", f"missing key {key!r}")
            complete = False
    return complete


def check_precision(cfg, report):
    dtype = cfg.sim.get("network_dtype", "float64")
    matmul = cfg.sim.get("matmul_precision", "highest")
    if dtype not in DTYPES:
        report.error(
            "config0.network_dtype", f"{dtype!r}, expected one of {list(DTYPES)}"
        )
    if matmul not in MATMUL_PRECISIONS:
        report.error(
            "config0.matmul_precision",
            f"{matmul!r}, expected one of {list(MATMUL_PRECISIONS)}",
        )
    elif dtype != "float64" and matmul != "highest":
        report.error(
            "config0.matmul_precision",
            f"{matmul!r} with network_dtype {dtype!r}: float32 networks need "
            "'highest' (TF32 and bfloat16 matmuls are inaccurate for log psi)",
        )


def check_sampler(cfg, devices, report):
    setup = resolve_sampler_setup(cfg.sim["sampler"])
    where = f"config0.sampler ({setup['selection']})"
    counts = {}
    for key in ("n_chains_per_rank", "n_samples_per_chain"):
        value = setup.get(key)
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            counts[key] = value
        else:
            report.error(where, f"{key} = {value!r}, expected a positive integer")
    if len(counts) < 2:
        return
    per_device = counts["n_chains_per_rank"] * counts["n_samples_per_chain"]
    chunk = setup.get("chunk_vstate")
    if chunk is not None and (not isinstance(chunk, int) or per_device % chunk):
        report.error(
            where,
            f"chunk_vstate = {chunk!r} must divide the samples per "
            f"device, n_chains_per_rank x n_samples_per_chain = {per_device}",
        )
    report.notes.append(
        f"samples: {devices} device(s) x {counts['n_chains_per_rank']} chains x "
        f"{counts['n_samples_per_chain']} = {devices * per_device}"
    )


def check_callbacks(cfg, report):
    callback = cfg.sim["callback"]
    for key in sorted(set(callback) - CALLBACK_KEYS):
        report.warning("config0.callback", f"unknown key {key!r} (never read)")
    if not callback.get("keeper"):
        report.error(
            "config0.callback.keeper",
            "must be true: the results are taken from the kept best state",
        )
        return
    keeper_setup = callback.get("keeper_setup", {})
    for key in sorted(set(keeper_setup) - KEEPER_SETUP_KEYS):
        report.warning(
            "config0.callback.keeper_setup", f"unknown key {key!r} (never read)"
        )
    try:
        check_modes(keeper_setup.get("mode", []))
    except ValueError as exc:
        report.error("config0.callback.keeper_setup.mode", str(exc))


def check_warm_start(cfg, report, skip_paths):
    load = cfg.hydra["load_model"]
    if not (load["parameters"] or load["sampler"]) or skip_paths:
        return
    for path in load["load_from"]:
        try:
            resolve_load_path(path)
        except FileNotFoundError as exc:
            report.error("config2.load_model.load_from", str(exc))


# A stage whose template, storage or wrapper options do not build: reading its
# sector (the Sequivariant stride) or the coupling model of its sweep fails
# with one of these (models check their parameters with assert).
SECTOR_BUILD_ERRORS = (
    KeyError,
    TypeError,
    ValueError,
    NotImplementedError,
    IndexError,
    AssertionError,
)


def check_sectors(cfg, report, skip_paths):
    """The rules of Hydra/sector_compatibility.py, for every size."""
    for size in cfg.cm["sizes"]:
        where = f"size {size}"
        try:
            models = ModelFactory(size, cfg.cm).coupling_models()
            sectors = check_sector_compatibility(
                cfg.nn,
                tuple(size),
                check_sources=not skip_paths,
                models=models,
                sz_total=cfg.sim["sz_total"],
            )
        except SECTOR_BUILD_ERRORS as exc:  # the dry run says why
            report.warning(where, f"sectors not checked: {type(exc).__name__}: {exc}")
            continue
        for stage, message in sectors.errors:
            report.error(f"{where}, {stage}", message)
        for stage, message in sectors.warnings:
            report.warning(f"{where}, {stage}", message)
        report.notes.extend(f"{where}, {note}" for note in sectors.notes)


# ----------------------------------------------------------------------------
# 3. Dry run


def _origin(exc):
    """'file:line' of the innermost frame of the exception."""
    frame = traceback.extract_tb(exc.__traceback__)[-1]
    return f"{os.path.relpath(frame.filename)}:{frame.lineno}"


def dry_run(cfg, report, skip_paths):
    """Set up every size as VMC_simulation does, without sampling or training."""
    set_network_dtype(cfg.sim.get("network_dtype", "float64"))
    set_matmul_precision(cfg.sim.get("matmul_precision", "highest"))
    sampler_setup = resolve_sampler_setup(cfg.sim["sampler"])
    n_samples = (
        sampler_setup["n_chains_per_rank"] * sampler_setup["n_samples_per_chain"]
    )
    for size in cfg.cm["sizes"]:
        where = f"size {size}, setup"
        try:
            n_sites = int(np.prod(size))
            hilbert = nk.hilbert.Spin(s=1 / 2, N=n_sites, total_sz=cfg.sim["sz_total"])
            model_factory = ModelFactory(size, cfg.cm)
            next(iter(model_factory.get_params()))  # first point of the sweep
            cm_model = model_factory.get_model()
            hamiltonian = cm_model.cm.build_hamiltonian(
                hilbert, S_operators=cfg.cm["S_operators"]
            )
            hydra = Hydra(cfg.nn, lattice_size=size, hilbert=hilbert)
            sampler = SamplerFactory(sampler_setup, cm_model=cm_model).get_sampler(
                hilbert
            )
            key = jax.random.key(0)

            def make_state(model, eon=0):
                return simulation.make_vstate(
                    sampler,
                    model,
                    sampler_setup,
                    n_samples,
                    jax.random.fold_in(key, eon),
                )

            vstate = make_state(hydra.model)
            if hydra.load_model and not skip_paths:
                where = f"size {size}, warm start"
                vstate = hydra.load_vstate(vstate)
            where = f"size {size}, schedule"
            schedule = Schedule(
                cfg.sim["schedule"], hydra.get_code2path(vstate.parameters)
            )
            diag_shifts, _ = schedule.get_diag_shift_schedule()
            with tempfile.TemporaryDirectory() as folder:
                where = f"size {size}, callbacks"
                Callback(
                    cfg.sim["callback"],
                    total_epochs=schedule.total_epochs,
                    H=hamiltonian,
                    N=n_sites,
                    sim_label_folder=os.path.join(folder, "run"),
                    stage_epochs=schedule.stage_epochs,
                )
            hamiltonian_jax = hamiltonian.to_jax_operator()
            for period, (lr_period, info, change) in enumerate(schedule.schedule()):
                where = f"size {size}, period {period + 1} (stage {schedule.eon})"
                optimizer = schedule.transform_optimizer(
                    vstate.parameters, cfg.sim["optimizer"], info, lr_period
                )
                VMCBuilder(cfg.sim["VMC"]).build(
                    hamiltonian=hamiltonian_jax,
                    optimizer=optimizer,
                    variational_state=vstate,
                    diag_shift=diag_shifts[period],
                )
                if change:
                    where = f"size {size}, change to stage {schedule.eon + 1}"
                    schedule.eon += 1
                    hydra.arch_evol(vstate.parameters)
                    vstate = make_state(hydra.model, eon=schedule.eon)
                    vstate.parameters = hydra.weight_transplantation(vstate.parameters)
                    schedule.update_eon_code2path(
                        hydra.get_code2path(vstate.parameters)
                    )
        except Exception as exc:  # every failure of the setup is a configuration error
            report.error(where, f"{type(exc).__name__}: {exc} ({_origin(exc)})")
        else:
            report.notes.append(
                f"size {size}: {schedule.total_periods} period(s), "
                f"{len(schedule.stage_epochs)} stage(s), {schedule.total_epochs} epochs, "
                f"{vstate.n_parameters} parameters in the last stage"
            )


# ----------------------------------------------------------------------------


def validate(paths, devices=1, skip_paths=False, build=True):
    """Report of the checks of the four JSON at paths."""
    report = Report()
    try:
        cfg = simulation.load_configs(paths)
    except (OSError, json.JSONDecodeError) as exc:
        report.error("files", f"{type(exc).__name__}: {exc}")
        return report
    if not check_structure(cfg, report):
        return report
    check_precision(cfg, report)
    check_sampler(cfg, devices, report)
    check_callbacks(cfg, report)
    check_warm_start(cfg, report, skip_paths)
    check_sectors(cfg, report, skip_paths)
    if build and not report.errors:
        dry_run(cfg, report, skip_paths)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "-c",
        "--config",
        action="append",
        required=True,
        help="the four JSON, in order: config0, config1, config2, config3",
    )
    parser.add_argument(
        "--devices", type=int, default=1, help="GPUs of the run (for the sample count)"
    )
    parser.add_argument(
        "--skip-paths",
        action="store_true",
        help="do not check warm-start sources (paths of another machine)",
    )
    parser.add_argument(
        "--no-build",
        action="store_true",
        help="only the structure and consistency checks",
    )
    args = parser.parse_args(argv)
    if len(args.config) != 4:
        parser.error("four -c files are needed: config0, config1, config2, config3")

    report = validate(args.config, args.devices, args.skip_paths, not args.no_build)
    report.print()
    return 1 if report.errors else 0


if __name__ == "__main__":
    sys.exit(main())
