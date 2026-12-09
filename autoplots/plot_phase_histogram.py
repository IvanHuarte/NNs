#!/home/ihuarte/Escritorio/Ivan/NNs/.venv/bin/python
"""
Histograms of the phases arg psi(sigma) of one saved state on its samples
(drawn from |psi|^2), raw and relative to the Marshall sign
(-1)^(up spins on the x + y even sublattice), both centered on their circular
mean. A real state shows two peaks (0 and pi); the Marshall-relative weight
near 0 measures how close the sign structure is to Marshall's.

    autoplots/plot_phase_histogram.py RUN [--state best] [--samples 8192]

Writes <run>/measures/<state>/phases.{json,npz,png}.
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from autoplots.saved_state import (  # noqa: E402
    add_state_arguments,
    load_saved_state,
    resolve_cli_state,
    write_summary,
)

N_BINS = 90
NEAR_ZERO = np.pi / 4  # |phase| below this counts as "Marshall-like"


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_state_arguments(ap)
    args = ap.parse_args()
    spec, out = resolve_cli_state(args)

    from Hydra.wavefunction_diagnostics import marshall_sign_agreement, sample_phases

    run = load_saved_state(
        args.run,
        spec,
        n_samples=args.samples,
        chunk_size=args.chunk,
        n_chains=args.chains,
    )
    phases, relative = sample_phases(
        run.vstate, chunk_size=run.vstate.chunk_size or 1024
    )
    summary = {
        "run": os.path.abspath(args.run),
        "state": spec.tag,
        "stage": run.stage,
        "L": run.size[0],
        "n_samples": int(phases.size),
        "marshall_sign_agreement": marshall_sign_agreement(relative),
        "fraction_marshall_like": float(np.mean(np.abs(relative) < NEAR_ZERO)),
        "phase_std": float(np.std(phases)),
    }
    write_summary(out, "phases", summary)
    np.savez(os.path.join(out, "phases.npz"), phases=phases, marshall_relative=relative)
    plot(out, phases, relative, summary)


def plot(out, phases, relative, summary):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4), sharey=True)
    bins = np.linspace(-np.pi, np.pi, N_BINS + 1)
    for ax, values, label in (
        (axes[0], phases, r"$\arg\psi(\sigma)$"),
        (axes[1], relative, r"$\arg\psi(\sigma) - \pi N_\uparrow^A(\sigma)$"),
    ):
        ax.hist(values, bins=bins, density=True)
        ax.set_xlabel(label + " (rad)")
        ax.set_xticks([-np.pi, 0, np.pi], [r"$-\pi$", "0", r"$\pi$"])
    axes[0].set_ylabel(r"density over samples $\sim|\psi|^2$")
    axes[1].set_title(
        f"Marshall agreement <cos> = {summary['marshall_sign_agreement']:.3f}",
        fontsize=9,
    )
    fig.suptitle(
        f"L = {summary['L']}, {summary['state']}, {summary['n_samples']} samples",
        fontsize=10,
    )
    fig.tight_layout()
    path = os.path.join(out, "phases.png")
    fig.savefig(path, dpi=150)
    print(f"plot: {path}")


if __name__ == "__main__":
    main()
