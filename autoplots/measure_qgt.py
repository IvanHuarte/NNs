#!/home/ihuarte/Escritorio/Ivan/NNs/.venv/bin/python
"""
Spectrum of the quantum geometric tensor (QGT, the SR matrix S) of one saved
state of a run: eigenvalues, effective rank at several relative thresholds and
participation ratio. How many directions of parameter space the state really
uses (Dash et al., Commun. Phys. 8, 92 (2025), arXiv:2402.01565).

    autoplots/measure_qgt.py RUN [--state best] [--samples 2048]

Writes <run>/measures/<state>/qgt.{json,npz,png}. Memory: the Jacobian has
2 x samples x parameters entries, as in one SR step of the run.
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

RELATIVE_THRESHOLDS = (1e-2, 1e-4, 1e-6, 1e-8, 1e-10)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_state_arguments(ap)
    args = ap.parse_args()
    spec, out = resolve_cli_state(args)

    import jax

    from Hydra.wavefunction_diagnostics import (
        effective_rank,
        participation_ratio,
        qgt_spectrum,
    )

    run = load_saved_state(
        args.run,
        spec,
        n_samples=args.samples,
        chunk_size=args.chunk,
        n_chains=args.chains,
    )
    eig = qgt_spectrum(run.vstate, chunk_size=run.vstate.chunk_size)
    n_parameters = sum(p.size for p in jax.tree_util.tree_leaves(run.vstate.parameters))
    summary = {
        "run": os.path.abspath(args.run),
        "state": spec.tag,
        "stage": run.stage,
        "L": run.size[0],
        "n_samples": int(run.vstate.n_samples),
        "n_parameters": int(n_parameters),
        "largest_eigenvalue": float(eig[0]),
        "trace": float(eig.sum()),
        "participation_ratio": participation_ratio(eig),
        "effective_rank": {
            f"{t:.0e}": effective_rank(eig, t) for t in RELATIVE_THRESHOLDS
        },
    }
    write_summary(out, "qgt", summary)
    np.savez(os.path.join(out, "qgt.npz"), eigenvalues=eig)
    plot(out, eig, summary)


def plot(out, eig, summary):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 3.6))
    ax.semilogy(np.arange(1, eig.size + 1), eig / eig[0], lw=1)
    ax.set_xlabel("eigenvalue index")
    ax.set_ylabel(r"$\lambda_k / \lambda_1$")
    ax.set_title(
        f"QGT, L = {summary['L']}, {summary['state']}: PR = "
        f"{summary['participation_ratio']:.1f}, "
        f"{summary['n_samples']} samples, {summary['n_parameters']} params",
        fontsize=8,
    )
    fig.tight_layout()
    path = os.path.join(out, "qgt.png")
    fig.savefig(path, dpi=150)
    print(f"plot: {path}")


if __name__ == "__main__":
    main()
