"""
Run manifest: what is needed to rerun a simulation point or to trace it back
to its job, written next to its outputs as <prefix>_manifest.json.

`write_manifest(path, collect_manifest(...))` runs when the point starts (a
job that dies keeps it) and `update_manifest` when it ends. Contents:

    created, finished      ISO times (finished is null until the end)
    git                    commit, branch and dirty flag (tracked files only)
                           of the repository that runs the simulation
    configs                path and sha256 of the four JSON as loaded; their
                           copies are in <UUID folder>/config_files/
    seed                   seed of the parameters and the sampler
    versions               python, jax, jaxlib, netket, flax, optax, orbax,
                           numpy, the CUDA plugin and the platform version
    precision              network dtype and matmul precision
    devices                backend, device kinds and counts
    slurm                  job id, name, partition, nodes (null outside Slurm)
    host                   machine name
    warm_start             load_model of config2 (null without a warm start)

At the end: exit message, timing (StepTimer summary) and the results JSON.
"""

import hashlib
import json
import os
import platform
import socket
import subprocess
from datetime import datetime
from importlib import metadata

import jax

PACKAGES = ("jax", "jaxlib", "netket", "flax", "optax", "orbax-checkpoint", "numpy")
SLURM_VARIABLES = {
    "job_id": "SLURM_JOB_ID",
    "job_name": "SLURM_JOB_NAME",
    "partition": "SLURM_JOB_PARTITION",
    "nodelist": "SLURM_JOB_NODELIST",
    "cluster": "SLURM_CLUSTER_NAME",
}
REPOSITORY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _git(*args):
    """Output of git in the repository, or None if git or the repository are missing."""
    try:
        result = subprocess.run(
            ["git", "-C", REPOSITORY, *args],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip()


def git_state():
    """Commit, branch and dirty flag (modified tracked files) of the repository."""
    commit = _git("rev-parse", "HEAD")
    if commit is None:
        return {"commit": None, "branch": None, "dirty": None}
    status = _git("status", "--porcelain", "--untracked-files=no")
    return {
        "commit": commit,
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": None if status is None else bool(status),
    }


def _sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _version(package):
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def versions():
    """Versions of python, the numerical packages and the CUDA stack."""
    out = {"python": platform.python_version()}
    out.update({p: _version(p) for p in PACKAGES})
    out["cuda_plugin"] = next(
        (
            f"{name} {_version(name)}"
            for name in ("jax-cuda13-plugin", "jax-cuda12-plugin")
            if _version(name)
        ),
        None,
    )
    try:
        out["platform"] = jax.devices()[0].client.platform_version
    except (AttributeError, IndexError, RuntimeError):
        out["platform"] = None
    return out


def devices():
    """Backend, device kinds and counts seen by JAX."""
    all_devices = jax.devices()
    return {
        "backend": jax.default_backend(),
        "count": jax.device_count(),
        "process_count": jax.process_count(),
        "kinds": sorted({d.device_kind for d in all_devices}),
    }


def collect_manifest(
    config_paths, seed, *, network_dtype, matmul_precision, load_model=None
):
    """Manifest of a simulation point that starts now."""
    return {
        "created": _now(),
        "finished": None,
        "git": git_state(),
        "configs": [
            {"path": os.path.abspath(p), "sha256": _sha256(p)} for p in config_paths
        ],
        "seed": seed,
        "versions": versions(),
        "precision": {
            "network_dtype": network_dtype,
            "matmul_precision": matmul_precision,
        },
        "devices": devices(),
        "slurm": {key: os.environ.get(var) for key, var in SLURM_VARIABLES.items()},
        "host": socket.gethostname(),
        "warm_start": load_model or None,
    }


def write_manifest(path, manifest):
    """Write the manifest to path (replaced atomically)."""
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(manifest, f, indent=2, default=str)
    os.replace(tmp, path)


def update_manifest(path, **fields):
    """Add fields to the manifest at path and stamp it as finished."""
    with open(path) as f:
        manifest = json.load(f)
    manifest.update(fields)
    manifest["finished"] = _now()
    write_manifest(path, manifest)
    return manifest
