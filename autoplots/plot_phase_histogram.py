#!/home/ihuarte/Escritorio/Ivan/NNs/.venv/bin/python
"""
Histogram of the phases arg psi(sigma) of one saved state on its samples
(drawn from |psi|^2), centered on their circular mean and shown on
[-pi/2, 3pi/2) with bins centered on 0 and pi: a real state shows two spikes,
at 0 and pi; a state with momentum k (2k != 0) covers the circle.

The label gives
- reality = |<exp(2 i phase)>|: 1 for a real state, about 0 for a complex one;
- the agreement |<exp(i (phase - pi N_up^A))>| with the sign rules of the
  Neel (Marshall) and stripe orders (Hydra.wavefunction_diagnostics.SIGN_RULES):
  1 when every sampled amplitude follows the rule.

    autoplots/plot_phase_histogram.py RUN [--state best] [--samples 8192]
    autoplots/plot_phase_histogram.py RUN --replot     # redraw, no sampling (--bins 720)

Writes <run>/measures/<state>/phases.{json,npz,png,pdf}.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from autoplots import measure_style  # noqa: E402
from autoplots.saved_state import (  # noqa: E402
    add_state_arguments,
    load_saved_state,
    resolve_cli_state,
    write_summary,
)

N_BINS = 360  # 1 degree wide; a multiple of 4 centers bins on 0 and pi


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_state_arguments(ap)
    ap.add_argument(
        "--replot", action="store_true", help="redraw from phases.{json,npz}"
    )
    ap.add_argument(
        "--bins", type=int, default=N_BINS, help=f"multiple of 4 (default {N_BINS})"
    )
    args = ap.parse_args()
    if args.bins <= 0 or args.bins % 4:
        ap.error(f"--bins must be a positive multiple of 4, got {args.bins}")
    spec, out = resolve_cli_state(args)
    if args.replot:
        phases, summary = _load(out)
    else:
        phases, summary = measure(args, spec)
        write_summary(out, "phases", summary)
        np.savez(os.path.join(out, "phases.npz"), phases=phases)
    plot(out, phases, summary, n_bins=args.bins)


def measure(args, spec):
    """(centered phases, summary) of the state named by the CLI options."""
    from Hydra.wavefunction_diagnostics import (
        SIGN_RULES,
        centered_phases,
        reality,
        sample_phases,
        sign_rule_agreement,
    )

    run = load_saved_state(
        args.run,
        spec,
        n_samples=args.samples,
        chunk_size=args.chunk,
        n_chains=args.chains,
    )
    sigma, phase = sample_phases(run.vstate, chunk_size=run.vstate.chunk_size or 1024)
    summary = {
        "run": os.path.abspath(args.run),
        "state": spec.tag,
        "stage": run.stage,
        "L": run.size[0],
        "n_samples": int(phase.size),
        "reality": reality(phase),
        "sign_rule_agreement": {
            name: sign_rule_agreement(sigma, phase, q) for name, q in SIGN_RULES.items()
        },
    }
    return centered_phases(phase), summary


def _load(out):
    with open(os.path.join(out, "phases.json")) as f:
        summary = json.load(f)
    if "sign_rule_agreement" not in summary:
        raise SystemExit(
            f"{out}/phases.json predates the sign-rule agreements: rerun without "
            "--replot"
        )
    return np.load(os.path.join(out, "phases.npz"))["phases"], summary


def plot(out, phases, summary, *, n_bins=N_BINS):
    plt = measure_style.pyplot()
    fig, ax = plt.subplots(figsize=(4.6, 2.5))
    width = 2 * np.pi / n_bins
    low = -np.pi / 2 - width / 2  # bin centers fall on 0 and pi
    shown = low + np.mod(phases - low, 2 * np.pi)
    bins = low + width * np.arange(n_bins + 1)
    ax.hist(shown, bins=bins, density=True, color=measure_style.BLUE)
    ax.set_xlim(bins[0], bins[-1])
    ax.set_xticks(
        [-np.pi / 2, 0, np.pi / 2, np.pi, 3 * np.pi / 2],
        [r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$", r"$3\pi/2$"],
    )
    ax.set_xlabel(r"$\arg\psi(\sigma) - \overline{\arg\psi}$")
    ax.set_ylabel(r"density of samples $\sigma\sim|\psi|^2$")
    lines = [f"reality: {summary['reality']:.3f}", "sign-rule agreement:"]
    lines += [
        f"  {_math_label(name)}: {value:.3f}"
        for name, value in summary["sign_rule_agreement"].items()
    ]
    ax.text(  # outside the axes: the spikes reach the top
        1.03,
        0.97,
        "\n".join(lines),
        transform=ax.transAxes,
        va="top",
        fontsize=7,
        bbox=measure_style.TEXT_BOX,
    )
    ax.set_title(
        f"{summary['L']}x{summary['L']}, {summary['state']} "
        f"(stage {summary['stage']}), {summary['n_samples']} samples"
    )
    measure_style.save(fig, out, "phases")


def _math_label(name):
    return name.replace("pi", r"$\pi$").replace("Neel", "Néel")


if __name__ == "__main__":
    main()
