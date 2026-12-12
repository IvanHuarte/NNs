#!/home/ihuarte/Escritorio/Ivan/NNs/.venv/bin/python
"""
Spin and dimer correlations of one saved state of a run (J1-J2 on an L x L
torus): C(r), D(r), structure factors, m^2 = S(pi,pi)/N and the correlation
ratios at (pi, pi) (Neel) and (pi, 0) (x dimers: columnar or plaquette VBS).
See Hydra/lattice_correlations.py for the estimators.

    autoplots/measure_correlations.py RUN [--state best_energy] [--samples 4096]
    autoplots/measure_correlations.py RUN --list
    autoplots/measure_correlations.py RUN --replot   # redraw, no sampling

Figure: one row for spins and one for x dimers, each with the real-space map
C(r) (D(r)), the decay with |r| along the axes and the diagonal, and the
structure factor S(q) = sum_r exp(i q.r) C(r) along a path of the Brillouin
zone. Writes <run>/measures/<state>/correlations.{json,npz,png,pdf}. Cost:
about 3 N network evaluations per sample (N = L^2), roughly one epoch.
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

# Brillouin-zone corners in units of pi
GAMMA, X_POINT, M_POINT, Y_POINT = (0, 0), (1, 0), (1, 1), (0, 1)
SPIN_PATH = (
    (GAMMA, r"$\Gamma$"),
    (X_POINT, "$X$"),
    (M_POINT, "$M$"),
    (GAMMA, r"$\Gamma$"),
)
# x dimers break the x <-> y symmetry: the path visits both X = (pi,0) and Y
DIMER_PATH = SPIN_PATH[:3] + ((Y_POINT, "$Y$"), (GAMMA, r"$\Gamma$"))
SIGNIFICANCE = 2  # points within this many standard errors of 0 are hollow
# decay panels: the axis and diagonal series are drawn over the grey "other r" cloud
OTHERS_Z, DIRECTION_Z = 2, 3


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_state_arguments(ap)
    ap.add_argument(
        "--replot", action="store_true", help="redraw from correlations.{json,npz}"
    )
    args = ap.parse_args()
    spec, out = resolve_cli_state(args)
    if args.replot:
        data, summary = _load(out)
    else:
        data, summary = measure(args, spec)
        write_summary(out, "correlations", summary)
        np.savez(os.path.join(out, "correlations.npz"), **data)
    plot(out, data, summary)


def measure(args, spec):
    """(arrays, summary) of the state named by the CLI options."""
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
    L = run.size[0]
    summary = {
        "run": os.path.abspath(args.run),
        "state": spec.tag,
        "stage": run.stage,
        "L": L,
        "n_samples": int(run.vstate.n_samples),
        "C_nn": float(spin.mean[1, 0]),  # <S_i . S_{i+x}>
        "C_nnn": float(spin.mean[1, 1]),  # <S_i . S_{i+x+y}>
        "m2_neel": float(lc.order_parameter_squared(s_spin, lc.NEEL_Q)),
        "S_pi_pi": float(s_spin[_index(lc.NEEL_Q, L)]),
        "R_neel": float(lc.correlation_ratio(s_spin, lc.NEEL_Q)),
        "mean_x_bond": mean_bond,
        "S_dimer_pi_0": float(s_dimer[_index(lc.COLUMNAR_X_Q, L)]),
        "R_dimer_pi_0": float(lc.correlation_ratio(s_dimer, lc.COLUMNAR_X_Q)),
    }
    data = {
        "spin": spin.mean,
        "spin_error": spin.error,
        "dimer": dimer.mean,
        "dimer_error": dimer.error,
        "S_spin": s_spin,
        "S_dimer": s_dimer,
    }
    return data, summary


def _load(out):
    with open(os.path.join(out, "correlations.json")) as f:
        summary = json.load(f)
    return dict(np.load(os.path.join(out, "correlations.npz"))), summary


def _index(q_units_of_pi, L):
    return tuple(int(round(c * L / 2)) % L for c in q_units_of_pi)


def structure_factor_error(error):
    """Bound on the standard error of S(q) for every q, sqrt(sum_r err(r)^2),
    treating the C(r) errors as independent."""
    return float(np.sqrt(np.sum(error**2)))


def brillouin_path(corners, L):
    """(arc length in units of pi, (qx index, qy index) per point, tick
    positions) along straight segments between corners (units of pi)."""
    arc, points, ticks = [0.0], [_index(corners[0], L)], [0.0]
    for start, end in zip(corners[:-1], corners[1:]):
        n0 = np.array([round(c * L / 2) for c in start])
        n1 = np.array([round(c * L / 2) for c in end])
        steps = int(np.max(np.abs(n1 - n0)))
        direction = (n1 - n0) // steps
        step_length = 2 / L * np.linalg.norm(direction)
        for s in range(1, steps + 1):
            n = n0 + s * direction
            points.append((int(n[0]) % L, int(n[1]) % L))
            arc.append(arc[-1] + step_length)
        ticks.append(arc[-1])
    return np.array(arc), points, ticks


def plot(out, data, summary):
    plt = measure_style.pyplot()
    L = data["spin"].shape[0]
    fig, axes = plt.subplots(
        2, 3, figsize=(7.2, 4.8), width_ratios=(1.1, 1, 1.1), layout="constrained"
    )
    _plot_map(fig, axes[0, 0], data["spin"], r"$C(\mathbf{r})$")
    _plot_map(fig, axes[1, 0], data["dimer"], r"$D(\mathbf{r})$")
    axes[0, 0].set_title(
        r"$C(\mathbf{r})=\langle \mathbf{S}_0\cdot\mathbf{S}_\mathbf{r}\rangle$"
    )
    axes[1, 0].set_title(
        r"$D(\mathbf{r})$, x bonds; $\langle\mathbf{S}_i\cdot\mathbf{S}_{i+x}\rangle$"
        f" = {summary['mean_x_bond']:.4f}"
    )
    _plot_decay(
        axes[0, 1],
        _staggered(L) * data["spin"],
        data["spin_error"],
        r"$(-1)^{x+y}\,C(\mathbf{r})$",
        (("axes (r, 0), (0, r)", "xy"), ("diagonal (r, r)", "d")),
    )
    _plot_decay(
        axes[1, 1],
        data["dimer"],
        data["dimer_error"],
        r"$|D(\mathbf{r})|$",
        (
            ("parallel (r, 0)", "x"),
            ("perpendicular (0, r)", "y"),
            ("diagonal (r, r)", "d"),
        ),
    )
    _plot_path(
        axes[0, 2],
        data["S_spin"],
        structure_factor_error(data["spin_error"]),
        SPIN_PATH,
        r"$S(\mathbf{q})$",
        "left",
        "\n".join(
            (
                rf"$S(\pi,\pi)$ = {summary['S_pi_pi']:.3f}",
                rf"$m^2 = S(\pi,\pi)/N$ = {summary['m2_neel']:.4f}",
                rf"$R_\mathrm{{AF}}$ = {summary['R_neel']:.3f}",
            )
        ),
    )
    _plot_path(
        axes[1, 2],
        data["S_dimer"],
        structure_factor_error(data["dimer_error"]),
        DIMER_PATH,
        r"$S_D(\mathbf{q})$",
        "right",
        "\n".join(
            (
                rf"$S_D(\pi,0)$ = {summary['S_dimer_pi_0']:.3f}",
                rf"$R_D$ = {summary['R_dimer_pi_0']:.3f}",
            )
        ),
    )
    fig.suptitle(
        f"{L}x{L}, {summary['state']} (stage {summary['stage']}), "
        f"{summary['n_samples']} samples",
        fontsize=9,
    )
    measure_style.save(fig, out, "correlations")


def _plot_map(fig, ax, values, label):
    """Correlation map over displacements r, centered on r = 0 (masked: its
    value, <S0.S0> = 3/4 or the dimer variance, would set the color scale)."""
    L = values.shape[0]
    shown = np.fft.fftshift(np.where(_origin(L), np.nan, values))
    vmin, vmax = measure_style.symmetric_limits(np.nan_to_num(shown))
    image = ax.imshow(
        shown.T,
        origin="lower",
        cmap=measure_style.DIVERGING,
        vmin=vmin,
        vmax=vmax,
        extent=(-L / 2 - 0.5, L / 2 - 0.5, -L / 2 - 0.5, L / 2 - 0.5),
    )
    ax.plot(0, 0, "kx", ms=4, mew=0.8)
    ticks = np.arange(-(L // 2), L // 2, 2)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xlabel("$r_x$")
    ax.set_ylabel("$r_y$")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.03, label=label)


def _plot_decay(ax, values, error, label, series):
    """|values| against |r| on log axes: one line per direction, other
    displacements in grey underneath; hollow markers are within SIGNIFICANCE
    errors of 0."""
    from matplotlib.ticker import NullFormatter, ScalarFormatter

    L = values.shape[0]
    distance = _torus_distance(L)
    others = ~_origin(L)
    colors = (measure_style.BLUE, measure_style.ORANGE, measure_style.GREEN)
    for (name, direction), color in zip(series, colors):
        others &= ~_equivalent_to(L, direction)
        idx = _direction(L, direction[0])
        _decay_points(
            ax, distance[idx], values[idx], error[idx], color, name, "-", DIRECTION_Z
        )
    _decay_points(
        ax,
        distance[others],
        values[others],
        error[others],
        measure_style.GREY,
        "other r",
        "",
        OTHERS_Z,
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(range(1, int(distance.max()) + 1))
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r"$|\mathbf{r}|$ (sites, torus)")
    ax.set_ylabel(label)
    ax.legend(loc="best", handlelength=1.2, fontsize=6.5)


def _decay_points(ax, distance, values, error, color, name, line, zorder):
    order = np.argsort(distance, kind="stable")
    distance, values, error = distance[order], values[order], error[order]
    size = np.abs(values)
    significant = size > SIGNIFICANCE * error
    if line:
        ax.plot(distance, size, line, color=color, lw=0.8, zorder=zorder)
    ax.plot([], [], line or "o", color=color, ms=3, lw=0.8, label=name)
    for mask, face in ((significant, color), (~significant, "none")):
        ax.errorbar(
            distance[mask],
            size[mask],
            np.minimum(error[mask], 0.95 * size[mask]),  # keep bars on log axes
            fmt="o",
            ms=3 if line else 2,
            color=color,
            mfc=face,
            elinewidth=0.6,
            zorder=zorder,
        )


def _plot_path(ax, s_q, error, corners, label, text_side, text):
    L = s_q.shape[0]
    arc, points, ticks = brillouin_path([c for c, _ in corners], L)
    values = np.array([s_q[p] for p in points])
    ax.errorbar(arc, values, error, fmt="o-", ms=3, lw=0.8, color=measure_style.BLUE)
    ax.set_xticks(ticks, [name for _, name in corners])
    ax.set_xlim(ticks[0], ticks[-1])
    ax.set_ylim(min(0.0, values.min()), 1.45 * values.max())  # room for the label
    for tick in ticks[1:-1]:
        ax.axvline(tick, color="0.75", lw=0.5, zorder=0)
    ax.set_ylabel(label)
    ax.set_xlabel(r"$\mathbf{q}$")
    ax.text(
        0.97 if text_side == "right" else 0.03,
        0.97,
        text,
        transform=ax.transAxes,
        ha=text_side,
        va="top",
        fontsize=7,
        bbox=measure_style.TEXT_BOX,
    )


def _origin(L):
    mask = np.zeros((L, L), dtype=bool)
    mask[0, 0] = True
    return mask


def _direction(L, direction):
    """Index arrays of r = (n, 0), (0, n) or (n, n), n = 1..L/2."""
    n = np.arange(1, L // 2 + 1)
    zero = np.zeros_like(n)
    return {"x": (n, zero), "y": (zero, n), "d": (n, n)}[direction]


def _equivalent_to(L, directions):
    """Mask of the displacements equivalent under r -> -r (per axis) to the
    directions "x" (r, 0), "y" (0, r) or "d" (r, r), r >= 1."""
    d = np.minimum(np.arange(L), L - np.arange(L))
    dx, dy = d[:, None] + 0 * d[None], 0 * d[:, None] + d[None]
    nonzero = (dx + dy) > 0
    masks = {"x": dy == 0, "y": dx == 0, "d": dx == dy}
    return nonzero & np.any([masks[c] for c in directions], axis=0)


def _torus_distance(L):
    d = np.minimum(np.arange(L), L - np.arange(L))
    return np.sqrt(d[:, None] ** 2 + d[None] ** 2)


def _staggered(L):
    x = np.arange(L)
    return (-1.0) ** (x[:, None] + x[None])


if __name__ == "__main__":
    main()
