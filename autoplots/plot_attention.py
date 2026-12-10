#!/home/ihuarte/Escritorio/Ivan/NNs/.venv/bin/python
"""
What the mixing layers of one saved state learned, read from its parameters
(no sampling, CPU is enough):

- ViT2D (positional attention): every head mixes tokens with weights
  alpha(dr) that depend only on the token offset dr, not on the input. Maps
  of alpha(dr) per block and head, and |alpha| against the token distance.
- CvT3: attention depends on the input; its fixed part are the depthwise
  kernels of the Q, K and V convolutions. Mean |kernel| over channels per
  kernel offset, per block.

    autoplots/plot_attention.py RUN [--state best]

Writes <run>/measures/<state>/attention.{json,npz,png}.
"""

import argparse
import os
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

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
    """{'<stage>_<block>_<Q|K|V>': mean |kernel| over channels} of CvT3."""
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
        maps[key] = np.abs(value).mean(axis=(2, 3))  # (kh, kw)
    return dict(sorted(maps.items(), key=lambda kv: _numbers(kv[0])))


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
        summary[key] = {"center_weight": float(kernel[1, 1] / kernel.sum())}
    return summary


def _numbers(key):
    return [int(n) for n in re.findall(r"\d+", key)] + [key]


def plot_positional(out, positional, tag):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blocks = sorted({k.split("_")[0] for k in positional}, key=_numbers)
    heads = sorted({k.split("_")[1] for k in positional}, key=_numbers)
    fig, axes = plt.subplots(
        len(blocks),
        len(heads) + 1,
        figsize=(2.2 * (len(heads) + 1), 2.2 * len(blocks)),
        squeeze=False,
    )
    for b, block in enumerate(blocks):
        for h, head in enumerate(heads):
            ax = axes[b, h]
            alpha = positional.get(f"{block}_{head}")
            if alpha is None:
                ax.axis("off")
                continue
            limit = np.abs(alpha).max()
            ax.imshow(
                np.fft.fftshift(alpha).T,
                origin="lower",
                cmap="RdBu_r",
                vmin=-limit,
                vmax=limit,
            )
            ax.set_title(f"{block} {head}", fontsize=7)
            ax.set_xticks([])
            ax.set_yticks([])
        ax = axes[b, -1]
        for head in heads:
            alpha = positional.get(f"{block}_{head}")
            if alpha is not None:
                ax.plot(
                    token_distance(alpha.shape).ravel(),
                    np.abs(alpha).ravel(),
                    ".",
                    ms=3,
                )
        ax.set_xlabel("token distance", fontsize=7)
        ax.set_ylabel(r"$|\alpha|$", fontsize=7)
    fig.suptitle(
        f"ViT positional attention alpha(dr), centered at dr = 0 ({tag})", fontsize=9
    )
    fig.tight_layout()
    path = os.path.join(out, "attention.png")
    fig.savefig(path, dpi=150)
    print(f"plot: {path}")


def plot_kernels(out, kernels, tag):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blocks = sorted({k.rsplit("_", 1)[0] for k in kernels}, key=_numbers)
    fig, axes = plt.subplots(
        len(blocks), 3, figsize=(6, 2 * len(blocks)), squeeze=False
    )
    for b, block in enumerate(blocks):
        for c, name in enumerate(QKV_NAMES):
            ax = axes[b, c]
            kernel = kernels.get(f"{block}_{name}")
            if kernel is None:
                ax.axis("off")
                continue
            image = ax.imshow(kernel.T, origin="lower", cmap="viridis")
            fig.colorbar(image, ax=ax, fraction=0.046)
            ax.set_title(f"{block} {name}", fontsize=7)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle(
        f"CvT depthwise Q/K/V kernels, mean |w| over channels ({tag})", fontsize=9
    )
    fig.tight_layout()
    path = os.path.join(out, "kernels.png")
    fig.savefig(path, dpi=150)
    print(f"plot: {path}")


if __name__ == "__main__":
    main()
