#!/home/ihuarte/Escritorio/Ivan/NNs/.venv/bin/python
"""
Spin and dimer correlations of one saved state of a run (J1-J2 on an L x L
torus): C(r), D(r), structure factors, m^2 = S(pi,pi)/N and the correlation
ratios at (pi, pi) (Neel) and (pi, 0) (x dimers: columnar or plaquette VBS).
See Hydra/lattice_correlations.py for the estimators.

    autoplots/measure_correlations.py RUN [--state best_energy] [--samples 4096]
    autoplots/measure_correlations.py RUN --list

Writes <run>/measures/<state>/correlations.{json,npz,png}. Cost: about
3 N network evaluations per sample (N = L^2), roughly one training epoch.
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


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_state_arguments(ap)
    args = ap.parse_args()
    spec, out = resolve_cli_state(args)

    import jax

    from Hydra import lattice_correlations as lc

    run = load_saved_state(
        args.run,
        spec,
        n_samples=args.samples,
        chunk_size=args.chunk,
        n_chains=args.chains,
    )
    chunk = run.vstate.chunk_size or 1024
    key_spin, key_dimer = jax.random.split(jax.random.key(args.seed))
    spin = lc.spin_correlations(run.vstate, key_spin, chunk_size=chunk)
    dimer, mean_bond = lc.dimer_correlations(run.vstate, key_dimer, chunk_size=chunk)
    s_spin = lc.structure_factor(spin.mean)
    s_dimer = lc.structure_factor(dimer.mean)

    summary = {
        "run": os.path.abspath(args.run),
        "state": spec.tag,
        "stage": run.stage,
        "L": run.size[0],
        "n_samples": int(run.vstate.n_samples),
        "C_nn": float(spin.mean[1, 0]),  # <S_i . S_{i+x}>
        "C_nnn": float(spin.mean[1, 1]),  # <S_i . S_{i+x+y}>
        "m2_neel": float(lc.order_parameter_squared(s_spin, lc.NEEL_Q)),
        "S_pi_pi": float(s_spin[_index(lc.NEEL_Q, run.size[0])]),
        "R_neel": float(lc.correlation_ratio(s_spin, lc.NEEL_Q)),
        "mean_x_bond": mean_bond,
        "S_dimer_pi_0": float(s_dimer[_index(lc.COLUMNAR_X_Q, run.size[0])]),
        "R_dimer_pi_0": float(lc.correlation_ratio(s_dimer, lc.COLUMNAR_X_Q)),
    }
    write_summary(out, "correlations", summary)
    np.savez(
        os.path.join(out, "correlations.npz"),
        spin=spin.mean,
        spin_error=spin.error,
        dimer=dimer.mean,
        dimer_error=dimer.error,
        S_spin=s_spin,
        S_dimer=s_dimer,
    )
    plot(out, spin, dimer, s_spin, s_dimer, summary)


def _index(q_units_of_pi, L):
    return tuple(int(round(c * L / 2)) % L for c in q_units_of_pi)


def plot(out, spin, dimer, s_spin, s_dimer, summary):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    L = spin.mean.shape[0]
    fig, axes = plt.subplots(2, 2, figsize=(9, 7.5))
    distance, sign = _torus_distance(L), _neel_sign(L)
    for ax, corr, label in (
        (axes[0, 0], spin, r"$(-1)^{x+y}\,C(r)$"),
        (axes[0, 1], dimer, r"$|D(r)|$"),
    ):
        values = sign * corr.mean if corr is spin else np.abs(corr.mean)
        mask = distance > 0
        ax.errorbar(distance[mask], values[mask], corr.error[mask], fmt="o", ms=3)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("distance $|r|$ on the torus (sites)")
        ax.set_ylabel(label)
    for ax, s_q, title in (
        (axes[1, 0], s_spin, rf"$S(q)$, $R_{{AF}}$ = {summary['R_neel']:.3f}"),
        (axes[1, 1], s_dimer, rf"$S_D(q)$, $R_D$ = {summary['R_dimer_pi_0']:.3f}"),
    ):
        image = ax.imshow(
            np.fft.fftshift(s_q).T,
            origin="lower",
            extent=(-1 - 1 / L, 1 - 1 / L, -1 - 1 / L, 1 - 1 / L),
        )
        fig.colorbar(image, ax=ax)
        ax.set_xlabel(r"$q_x/\pi$")
        ax.set_ylabel(r"$q_y/\pi$")
        ax.set_title(title, fontsize=10)
    fig.suptitle(
        f"L = {L}, {summary['state']}: $m^2$ = {summary['m2_neel']:.4f}, "
        f"<D> = {summary['mean_x_bond']:.4f}",
        fontsize=11,
    )
    fig.tight_layout()
    path = os.path.join(out, "correlations.png")
    fig.savefig(path, dpi=150)
    print(f"plot: {path}")


def _torus_distance(L):
    d = np.minimum(np.arange(L), L - np.arange(L))
    return np.sqrt(d[:, None] ** 2 + d[None] ** 2)


def _neel_sign(L):
    x = np.arange(L)
    return (-1.0) ** (x[:, None] + x[None])


if __name__ == "__main__":
    main()
