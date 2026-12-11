#!/home/ihuarte/Escritorio/Ivan/NNs/.venv/bin/python
"""
What the mixing layers of one saved state learned, read from its parameters
(no sampling, CPU is enough):

- ViT2D (positional attention): every head mixes tokens with weights
  alpha(dr) that depend only on the token offset dr, not on the input. Maps
  of alpha(dr) per block and head, and |alpha| against the token distance.
- CvT3: attention depends on the input; its fixed part are the depthwise 3x3
  kernels that build Q, K and V from each site's neighbourhood, one kernel
  per channel. Their leading patterns: the right singular vectors of the
  (channels x 9) kernel matrix, each with its share of the squared norm (an
  "identity" pattern is a bright centre, a gradient is red on one side and
  blue on the other, a checkerboard is a staggered (Neel-like) filter).

Maps use a blue-white-red scale centered on zero, with a colour bar.

    autoplots/plot_attention.py RUN [--state best]

Writes <run>/measures/<state>/attention.{json,npz,png,pdf} (ViT) or
kernels.{png,pdf} (CvT).
"""

import argparse
import os
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from autoplots import measure_style  # noqa: E402
from autoplots.saved_state import (  # noqa: E402
    add_state_arguments,
    parse_state_spec,
    resolve_cli_state,
    state_paths,
    write_summary,
)

POSITIONAL_WEIGHT = "alpha_delta"
QKV_DEPTHWISE = re.compile(r"DepthPointwiseConv_([012])/Conv_0/kernel$")
QKV_NAMES = ("Q", "K", "V")
N_PATTERNS = 3  # leading kernel patterns shown per Q/K/V


class NoAttentionParametersError(ValueError):
    """The state has neither positional attention nor CvT Q/K/V kernels."""


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_state_arguments(ap, samples=False)
    args = ap.parse_args()
    spec, out = resolve_cli_state(args)

    from Hydra.NN.utils import load_pytree

    params_path, _ = state_paths(args.run, parse_state_spec(args.state))
    leaves = flat_parameters(load_pytree(params_path))
    positional = positional_attention_maps(leaves)
    kernels = qkv_kernel_maps(leaves)
    if not positional and not kernels:
        raise NoAttentionParametersError(
            f"{params_path}: no '{POSITIONAL_WEIGHT}' or CvT Q/K/V kernels"
        )
    summary = {"run": os.path.abspath(args.run), "state": spec.tag}
    summary.update(_summaries(positional, kernels))
    write_summary(out, "attention", summary)
    np.savez(os.path.join(out, "attention.npz"), **positional, **kernels)
    if positional:
        plot_positional(out, positional, spec.tag)
    if kernels:
        plot_kernels(out, kernels, spec.tag)


def flat_parameters(tree):
    """{'a/b/c': array} of a nested parameter dict."""
    flat = {}

    def walk(node, prefix):
        if isinstance(node, dict):
            for key, value in node.items():
                walk(value, f"{prefix}/{key}" if prefix else str(key))
        else:
            flat[prefix] = np.asarray(node)

    walk(tree, "")
    return flat


def positional_attention_maps(leaves):
    """{'block<b>_head<h>': alpha(dx, dy)} of the ViT2D positional heads."""
    maps = {}
    for path, value in leaves.items():
        if path.endswith(POSITIONAL_WEIGHT):
            block = re.search(r"ViT2DBlock_(\d+)", path)
            head = re.search(r"PositionalHead_(\d+)", path)
            key = f"block{block.group(1) if block else 0}_head{head.group(1) if head else 0}"
            maps[key] = value
    return dict(sorted(maps.items(), key=lambda kv: _numbers(kv[0])))


def qkv_kernel_maps(leaves):
    """{'<stage>_<block>_<Q|K|V>': depthwise kernels (kh, kw, channels)} of CvT3."""
    maps = {}
    for path, value in leaves.items():
        match = QKV_DEPTHWISE.search(path)
        if not match:
            continue
        stage = re.search(r"StageBlock_(\d+)", path)
        block = re.search(r"ConvProjectionBlock_(\d+)", path)
        key = (
            f"stage{stage.group(1) if stage else 0}_block{block.group(1) if block else 0}"
            f"_{QKV_NAMES[int(match.group(1))]}"
        )
        maps[key] = value[:, :, 0, :]  # depthwise: (kh, kw, 1, channels)
    return dict(sorted(maps.items(), key=lambda kv: _numbers(kv[0])))


def kernel_patterns(kernels, n_patterns):
    """(patterns (n, kh, kw), shares (n,)): the leading right singular vectors
    of the (channels x kh*kw) kernel matrix, unit norm, signed so that their
    largest entry is positive, and their share of the total squared norm."""
    kh, kw, channels = kernels.shape
    matrix = kernels.reshape(kh * kw, channels).T
    _, singular, rows = np.linalg.svd(matrix, full_matrices=False)
    patterns = rows[:n_patterns]
    signs = np.sign(patterns[np.arange(len(patterns)), np.abs(patterns).argmax(1)])
    shares = singular**2 / np.sum(singular**2)
    return (patterns * signs[:, None]).reshape(-1, kh, kw), shares[:n_patterns]


def token_distance(shape):
    dx = np.minimum(np.arange(shape[0]), shape[0] - np.arange(shape[0]))
    dy = np.minimum(np.arange(shape[1]), shape[1] - np.arange(shape[1]))
    return np.sqrt(dx[:, None] ** 2 + dy[None] ** 2)


def _summaries(positional, kernels):
    summary = {}
    for key, alpha in positional.items():
        distance = token_distance(alpha.shape)
        weight = np.abs(alpha)
        summary[key] = {
            "token_lattice": list(alpha.shape),
            "self_weight": float(weight[0, 0] / weight.sum()),
            "mean_distance": float((weight * distance).sum() / weight.sum()),
        }
    for key, kernel in kernels.items():
        weight = np.abs(kernel).mean(axis=2)
        _, shares = kernel_patterns(kernel, N_PATTERNS)
        summary[key] = {
            "center_weight": float(weight[1, 1] / weight.sum()),
            "pattern_shares": [float(s) for s in shares],
        }
    return summary


def _numbers(key):
    return [int(n) for n in re.findall(r"\d+", key)] + [key]


def plot_positional(out, positional, tag):
    """One map per block (row) and head (column), each scaled by its own
    max |alpha| (given in the title) so that all share one colour bar; and the
    head-averaged decay of |alpha| with the token distance per block."""
    plt = measure_style.pyplot()
    blocks = sorted({k.split("_")[0] for k in positional}, key=_numbers)
    heads = sorted({k.split("_")[1] for k in positional}, key=_numbers)
    fig, axes = plt.subplots(
        len(blocks),
        len(heads),
        figsize=(0.95 * len(heads) + 0.9, 1.05 * len(blocks) + 0.5),
        squeeze=False,
        layout="constrained",
    )
    image = None
    for b, block in enumerate(blocks):
        for h, head in enumerate(heads):
            ax = axes[b, h]
            ax.set_xticks([])
            ax.set_yticks([])
            alpha = positional.get(f"{block}_{head}")
            if alpha is None:
                ax.set_frame_on(False)
                continue
            image = _plot_alpha(ax, alpha)
            scale = np.abs(alpha).max()
            ax.set_title(f"h{h} ({scale:.2g})", fontsize=6.5)
        axes[b, 0].set_ylabel(block, fontsize=7)
    if image is not None:
        fig.colorbar(
            image,
            ax=axes,
            fraction=0.02,
            pad=0.01,
            label=r"$\alpha(\Delta\mathbf{r})/\max|\alpha|$",
        )
    fig.suptitle(
        r"ViT positional attention between tokens, centered on $\Delta\mathbf{r}=0$ "
        f"(x); $\\max|\\alpha|$ in brackets ({tag})",
        fontsize=8,
    )
    measure_style.save(fig, out, "attention")
    _plot_attention_range(out, positional, blocks, tag)


def _plot_alpha(ax, alpha):
    """alpha / max|alpha| over token offsets, centered on dr = 0 (marked)."""
    ht, wt = alpha.shape
    image = ax.imshow(
        np.fft.fftshift(alpha / np.abs(alpha).max()).T,
        origin="lower",
        cmap=measure_style.DIVERGING,
        vmin=-1,
        vmax=1,
        extent=(
            -(ht // 2) - 0.5,
            ht - ht // 2 - 0.5,
            -(wt // 2) - 0.5,
            wt - wt // 2 - 0.5,
        ),
    )
    ax.plot(0, 0, "kx", ms=3, mew=0.6)
    return image


def _plot_attention_range(out, positional, blocks, tag):
    plt = measure_style.pyplot()
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    colors = (
        measure_style.BLUE,
        measure_style.ORANGE,
        measure_style.GREEN,
        measure_style.PINK,
    )
    for b, block in enumerate(blocks):
        maps = [a for k, a in positional.items() if k.startswith(block + "_")]
        distance = token_distance(maps[0].shape)
        weight = np.mean([np.abs(a) / np.abs(a).max() for a in maps], axis=0)
        shells = np.unique(np.round(distance, 6))
        mean = [weight[np.isclose(distance, d)].mean() for d in shells]
        ax.plot(shells, mean, "o-", ms=3, lw=0.8, color=colors[b % 4], label=block)
    ax.set_xlabel("token distance (tokens)")
    ax.set_ylabel(r"$\langle|\alpha|/\max|\alpha|\rangle_\mathrm{heads}$")
    ax.set_ylim(0, None)
    ax.legend()
    ax.set_title(f"range of the positional attention ({tag})")
    measure_style.save(fig, out, "attention_range")


def plot_kernels(out, kernels, tag):
    plt = measure_style.pyplot()
    blocks = sorted({k.rsplit("_", 1)[0] for k in kernels}, key=_numbers)
    n_cols = len(QKV_NAMES) * N_PATTERNS
    fig, axes = plt.subplots(
        len(blocks),
        n_cols,
        figsize=(0.75 * n_cols + 0.8, 0.95 * len(blocks) + 0.6),
        squeeze=False,
        layout="constrained",
    )
    image = None
    for b, block in enumerate(blocks):
        axes[b, 0].set_ylabel(block.replace("_", "\n"), fontsize=7)
        for c, name in enumerate(QKV_NAMES):
            kernel = kernels.get(f"{block}_{name}")
            patterns, shares = (
                kernel_patterns(kernel, N_PATTERNS) if kernel is not None else ([], [])
            )
            for p in range(N_PATTERNS):
                ax = axes[b, c * N_PATTERNS + p]
                ax.set_xticks([])
                ax.set_yticks([])
                if p >= len(patterns):
                    ax.set_frame_on(False)
                    continue
                image = ax.imshow(
                    patterns[p].T,
                    origin="lower",
                    cmap=measure_style.DIVERGING,
                    vmin=-1,
                    vmax=1,
                )
                ax.set_title(f"{name}$_{p + 1}$ {100 * shares[p]:.0f}%", fontsize=6.5)
    if image is not None:
        fig.colorbar(
            image, ax=axes, fraction=0.02, pad=0.01, label="pattern weight (unit norm)"
        )
    fig.suptitle(
        "CvT depthwise Q/K/V kernels: leading patterns over channels, "
        f"% of squared norm ({tag})",
        fontsize=8,
    )
    measure_style.save(fig, out, "kernels")


if __name__ == "__main__":
    main()
