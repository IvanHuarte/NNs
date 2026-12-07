import glob
import json
import os
import warnings
from dataclasses import dataclass

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.rcParams["toolbar"] = "None"  # ← DESACTIVA icono SVG corrupto
matplotlib.rcParams["figure.raise_window"] = False

warnings.filterwarnings("ignore", message="qt.svg")

from Hydra.label_utils import labels_from_artifact  # noqa: E402
from Hydra.lineage import (  # noqa: E402
    read_trace,
    run_prefix,
    selection_of,
    source_history,
)

# Older artifacts stored the energies divided by 4 (Pauli -> S units) while
# checkpoint metrics kept the raw Hamiltonian value. New artifacts carry
# results["energy_units"] and need no rescaling.
LEGACY_ENERGY_FACTOR = 4


def plot_schedule_setup(ax, setup):

    epochs, modes, lr_ins, rescale, eons_bound = (
        setup["epochs"],
        setup["modes"],
        setup["lr_instructions"],
        setup["rescale"],
        setup["eons_bound"],
    )

    total_epochs = int(np.array([epo for epo in epochs]).sum())
    ins_th = total_epochs // 15

    cum_epoch = 0
    for i, (epo, mode, lr) in enumerate(zip(epochs, modes, lr_ins)):
        if i != 0:
            ax.axvline(cum_epoch, color="grey", linestyle="--", alpha=0.5)

        period_label = f"{''.join(mode)}"
        if epo > ins_th:
            for rate in lr:
                period_label += f"\n{rate}"

        ax.text(
            cum_epoch + epo / 2,
            0.85 + 0.05 * (-1) ** i,
            period_label,
            horizontalalignment="center",
            verticalalignment="center",
            fontsize=8,
            color="black",
            transform=ax.get_xaxis_transform(),
        )

        cum_epoch += epo

    if rescale != 1.0:
        ax.text(
            0.5,
            0.95,
            f"Rescaled by {rescale}",
            horizontalalignment="center",
            verticalalignment="center",
            fontsize=10,
            color="black",
            transform=ax.transAxes,
        )
    eons_bound = [0] + eons_bound
    for i in range(len(eons_bound[1:])):
        ax.axvline(eons_bound[i], color="black", linestyle="--", alpha=0.7)
        ax.text(
            (eons_bound[i] + eons_bound[i + 1]) / 2,
            0.95,
            r"$Stage\;%d$" % i,
            horizontalalignment="center",
            verticalalignment="center",
            fontsize=12,
            color="black",
            transform=ax.get_xaxis_transform(),
        )


# ============================================================
# Training history
# ============================================================


@dataclass
class TrainingHistory:
    steps: np.ndarray
    energy: np.ndarray
    vscore: np.ndarray
    sigma: np.ndarray | None = None
    variance: np.ndarray | None = None
    error: np.ndarray | None = None  # |E - E_ref| / |E_ref|

    @classmethod
    def from_log(cls, log, N, E_ref=None, loss_name="Energy"):
        energy = np.array(log[loss_name]["Mean"]).real
        variance = np.real(np.array(log[loss_name]["Variance"]))
        return cls(
            steps=np.arange(len(energy)),
            energy=energy,
            vscore=N * variance / energy**2,
            sigma=np.array(log[loss_name]["Sigma"]).real,
            variance=variance,
            error=_rel_error(energy, E_ref),
        )


def _rel_error(energy, E_ref):
    if E_ref is None:
        return None
    return np.abs(np.asarray(energy) - E_ref) / np.abs(E_ref)


def plot_training(
    hist,
    *,
    title,
    E_global=None,
    E_irrep=None,
    irrep=None,
    info=None,
    schedule_setup=None,
    best_step=None,
    checkpoints=None,
    message=None,
    marker=None,
    xlim=None,
):
    """
    Energy / error / V-score of a training. The error panel is drawn when
    hist.error is available.

    best_step: index (in hist arrays) of the kept state, marked in gold
        (red when it had to be clamped to the last step).
    checkpoints: indices (in hist arrays) of the checkpointed steps.
    """
    has_error = hist.error is not None
    if has_error:
        fig, ax = plt.subplots(3, 1, figsize=(8, 18))
        ax_E, ax_err, ax_v = ax
    else:
        fig, ax = plt.subplots(2, 1, figsize=(8, 12))
        (ax_E, ax_v), ax_err = ax, None

    steps = hist.steps
    n = len(steps)
    x_end = xlim if xlim is not None else n

    best_color = "gold"
    if best_step is not None and best_step >= n:
        best_step, best_color = n - 1, "red"

    def marks(axis, y):
        if best_step is not None:
            axis.plot(
                steps[best_step], y[best_step], marker="o", ms=4, color=best_color
            )
        if checkpoints is not None:
            axis.plot(
                steps[checkpoints], y[checkpoints], ls="", marker="o", ms=3, color="tan"
            )

    # Energy
    ax_E.set_title(title)
    if E_global is not None:
        if hist.sigma is not None:
            ax_E.errorbar(
                steps,
                hist.energy,
                yerr=hist.sigma,
                fmt="none",
                ecolor="r",
                label="E_stdev",
            )
        ax_E.hlines(E_global, 0, x_end, color="green", label="ED global")
        if E_irrep is not None:
            ax_E.hlines(E_irrep, 0, x_end, color="orange", ls="--", label=f"ED {irrep}")
    ax_E.plot(steps, hist.energy, color="blue", marker=marker, ms=3, label="E")
    marks(ax_E, hist.energy)
    if info:
        ax_E.text(
            0.9,
            0.9,
            info,
            transform=ax_E.transAxes,
            fontsize=10,
            color="k",
            ha="center",
            va="center",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.7),
        )
    if schedule_setup is not None:
        plot_schedule_setup(ax_E, schedule_setup)
    ax_E.set_ylabel("Energy", fontsize=12)

    # Error
    if has_error:
        ax_err.plot(steps, hist.error, color="red", label="E")
        marks(ax_err, hist.error)
        ax_err.set_yscale("log")
        ax_err.set_ylabel("Error", fontsize=12)

    # V-score
    ax_v.plot(steps, hist.vscore, color="purple", label="Vscore")
    marks(ax_v, hist.vscore)
    ax_v.set_yscale("log")
    ax_v.set_ylabel("Vscore", fontsize=12)

    for axis in ax:
        axis.legend()
        axis.set_xlabel("Iteration")
        axis.grid()
        if xlim is not None:
            axis.set_xlim(0, 1.01 * xlim)

    if message:
        ax[-1].text(0.6, -0.1, message, transform=ax[-1].transAxes)

    return fig, ax


def _info_text(E_best, time_exe, E_global=None, E_irrep=None, best_step=None):
    lines = []
    if E_global is not None:
        lines.append(f"E_gr global: {E_global:.4f}")
        if E_irrep is not None:
            lines.append(f"E_gr irrep: {E_irrep:.4f}")
    lines.append(f"E_best: {E_best:.4f}")
    lines.append(f"time_exe: {time_exe:.2f}")
    if best_step is not None:
        lines.append(f"Best step: {best_step:d}")
    return "\n".join(lines)


def save_history(hist, file_prefix):
    """Write the history as .txt files; returns {name: path}."""
    paths = {
        "energy": file_prefix + "_energy.txt",
        "energy_dev": file_prefix + "_energy_dev.txt",
        "vscore": file_prefix + "_vscore.txt",
    }
    np.savetxt(paths["energy"], hist.energy)
    np.savetxt(paths["energy_dev"], hist.sigma)
    np.savetxt(paths["vscore"], hist.vscore)
    if hist.error is not None:
        paths["error"] = file_prefix + "_error.txt"
        np.savetxt(paths["error"], hist.error)
    return paths


# ============================================================
# End-of-simulation callback plot
# ============================================================


def dump_callback(
    log,
    *,
    ed,
    labels,
    write_folder,
    size,
    time_exe,
    best_step,
    best_energy,
    schedule_setup=None,
    do_each_checkpoint=None,
    message="",
    write_callback=True,
):
    """
    Plot (and optionally save as .txt) the training history of the RuntimeLog.

    ed: EDResult; labels: SimLabels; best_step/best_energy: the state kept by
    BestIterKeeper (the one whose results are saved).
    Returns the artifact paths {"plot", "energy", "energy_dev", "vscore", "error"}.
    """
    os.makedirs(write_folder, exist_ok=True)

    N = int(np.prod(size))
    hist = TrainingHistory.from_log(log, N, E_ref=ed.E_ref)

    checkpoints = (
        np.arange(0, len(hist.energy), do_each_checkpoint)
        if do_each_checkpoint is not None
        else None
    )
    fig, _ = plot_training(
        hist,
        title=labels.title,
        E_global=ed.E_global,
        E_irrep=ed.E_irrep,
        irrep=ed.irrep,
        info=_info_text(best_energy, time_exe, ed.E_global, ed.E_irrep),
        schedule_setup=schedule_setup,
        best_step=best_step,
        checkpoints=checkpoints,
        message=message,
    )

    file_prefix = write_folder + "Callback_" + labels.sim
    artifacts = {"plot": file_prefix + ".jpeg"}
    fig.tight_layout()
    fig.savefig(artifacts["plot"], dpi=600)
    plt.close(fig)

    if write_callback:
        artifacts.update(save_history(hist, file_prefix))

    return artifacts


def dump_lineage_callback(
    log, *, ed, labels, write_folder, size, best_step=None, maps=()
):
    """
    Plot of the source run (up to the state this run loaded) followed by this
    run, on one step axis, saved as Callback_<sim>_lineage.jpeg next to the
    callback plot. The source history comes from its <prefix>_trace.txt.

    best_step: index of the kept state in this run's history (marked in gold).
    Returns the path of the plot, or None for a cold start, a source that is
    not on this machine or a source whose trace cannot be read: the end of a
    run must not fail on the plot of another run.
    """
    source = _readable_source_history(write_folder, maps)
    if source is None:
        return None
    current = TrainingHistory.from_log(log, int(np.prod(size)), E_ref=ed.E_ref)
    fig = plot_lineage(
        current,
        source,
        title=labels.title,
        E_global=ed.E_global,
        E_irrep=ed.E_irrep,
        irrep=ed.irrep,
        E_ref=ed.E_ref,
        best_step=best_step,
    )
    return _save_lineage(fig, write_folder + "Callback_" + labels.sim)


def lineage_callback_from_traces(run_folder, maps=()):
    """
    The plot of dump_lineage_callback for a run that has finished, from the
    <prefix>_trace.txt of the run and of its source (for runs that ended before
    the plot existed, or whose results were copied to another machine).
    Saved as Callback_<prefix>_lineage.jpeg in the run folder; ED references
    and the kept step come from the results json when it is there.
    Returns the path, or None as dump_lineage_callback.
    """
    source = _readable_source_history(run_folder, maps)
    trace = read_trace(run_folder)
    if source is None or not trace or not trace["step"]:
        return None
    current = TrainingHistory(
        steps=np.asarray(trace["step"]),
        energy=np.asarray(trace["energy"]),
        vscore=np.asarray(trace["vscore"]),
    )
    results = _results_of(run_folder)
    best_step = results.get("best_step")
    best_index = trace["step"].index(best_step) if best_step in trace["step"] else None
    prefix = run_prefix(run_folder)
    fig = plot_lineage(
        current,
        source,
        title=selection_of(run_folder),
        E_global=results.get("E_gr_global"),
        E_irrep=results.get("E_gr_irrep"),
        best_step=best_index,
    )
    return _save_lineage(fig, os.path.join(run_folder, "Callback_" + prefix))


def plot_lineage(
    current,
    source,
    *,
    title,
    E_global=None,
    E_irrep=None,
    irrep=None,
    E_ref=None,
    best_step=None,
):
    """
    Figure of a source history (from Hydra.lineage.source_history, up to the
    loaded step) followed by the TrainingHistory of the run that loaded it,
    with a dotted line at the loaded step. best_step: index in current.
    """
    cut = source["loaded_step"]
    n_source = len(source["step"])
    steps = np.concatenate([source["step"], cut + current.steps])
    energy = np.concatenate([source["energy"], current.energy])
    hist = TrainingHistory(
        steps=steps,
        energy=energy,
        vscore=np.concatenate([source["vscore"], current.vscore]),
        error=_rel_error(energy, E_ref),
    )
    fig, ax = plot_training(
        hist,
        title=f"{title}\nfrom {source['selection']}",
        E_global=E_global,
        E_irrep=E_irrep,
        irrep=irrep,
        best_step=None if best_step is None else n_source + best_step,
        xlim=steps[-1],
    )
    for axis in np.atleast_1d(ax):
        axis.axvline(
            cut, color="black", ls=":", label=f"loaded: {source['kind']} (step {cut})"
        )
        axis.legend()
    return fig


def _readable_source_history(run_folder, maps):
    try:
        return source_history(run_folder, maps)
    except (OSError, ValueError, IndexError) as e:
        print(f"lineage plot skipped: source history unreadable ({e})")
        return None


def _results_of(run_folder):
    """results of the run's results json, or {} if it has none."""
    found = sorted(glob.glob(os.path.join(run_folder, "*results*.json")))
    if not found:
        return {}
    with open(found[-1]) as f:
        return json.load(f).get("results") or {}


def _save_lineage(fig, file_prefix):
    path = file_prefix + "_lineage.jpeg"
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path


# ============================================================
# Plot from checkpoints (plot_checkpoint.py)
# ============================================================


def checkpoint_callback(artifact, steps, energy, vscore, artifact_path=None):
    """
    Same plot as dump_callback from checkpoint metrics (energy, vscore at the
    checkpointed steps). artifact: results JSON (or None).
    """
    hist_kwargs = dict(
        steps=np.asarray(steps), energy=np.asarray(energy), vscore=np.asarray(vscore)
    )

    if artifact is None:
        hist = TrainingHistory(**hist_kwargs)
        return plot_training(
            hist, title="Callback", marker="o", xlim=steps[-1], info=None
        )

    results = artifact["results"]
    factor = 1 if "energy_units" in results else LEGACY_ENERGY_FACTOR

    def scaled(key):
        v = results.get(key)
        return None if v is None else float(np.real(v)) * factor

    E_global, E_irrep = scaled("E_gr_global"), scaled("E_gr_irrep")
    E_ref = E_irrep if E_irrep is not None else E_global
    irrep = (results.get("irrep_info") or {}).get("irrep")

    hist = TrainingHistory(**hist_kwargs, error=_rel_error(energy, E_ref))

    return plot_training(
        hist,
        title=labels_from_artifact(artifact, artifact_path).title,
        E_global=E_global,
        E_irrep=E_irrep,
        irrep=irrep,
        info=_info_text(
            scaled("E_best"),
            results["time_exe"],
            E_global,
            E_irrep,
            results["best_step"],
        ),
        schedule_setup=results.get("schedule_flat"),
        marker="o",
        xlim=artifact["SIM"]["schedule"].get("total_epochs", steps[-1]),
    )
