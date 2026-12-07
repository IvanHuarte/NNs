#!/home/ihuarte/Escritorio/Ivan/NNs/.venv/bin/python
"""
Lineage of a run: from a run back through the warm starts it came from, with
the exact state each one loaded.

A run is the folder of one simulation point (the UUID folder): it holds
<prefix>_manifest.json and config_files/. The manifest field "warm_start" (or,
for runs older than the manifest, load_model in config_files/config2_Hydra.json)
says which paths were loaded; each path names the source run and the state:

    *_checkpoint.orbax           checkpoint at epoch load_model["checkpoint"]
    *_best.orbax[/mode[/stageK]] a BestIterKeeper best (mode, stage, step, E, V)
    *results*.json               the final state of that run
    folder or glob               the newest results json under it, as when the
                                 run started (resolved now: newer runs may differ)

    ./trace_lineage.py <run folder or any file in it>
    ./trace_lineage.py <run> --map /fs/agustina/ihuarte/Escritorio/Ivan/NNs/=$HOME/Escritorio/Ivan/NNs/
    ./trace_lineage.py <run> --json

--map OLD=NEW (repeatable) rewrites path prefixes recorded on another machine.
The trace stops at a cold start or at a source missing on this machine.
"""

import argparse
import glob
import json
import os
import sys

MANIFEST_SUFFIX = "_manifest.json"
CONFIG2 = os.path.join("config_files", "config2_Hydra.json")
BEST_MODE_PREFERENCE = ("best", "best_energy", "best_vscore", "always")
METADATA = os.path.join("metrics", "metadata")


def find_run_folder(path):
    """The run folder that contains path: the nearest ancestor (or path itself)
    holding a *_manifest.json or a config_files/ folder; None if there is none."""
    folder = os.path.abspath(path if os.path.isdir(path) else os.path.dirname(path))
    while True:
        if _manifest_path(folder) or os.path.isfile(os.path.join(folder, CONFIG2)):
            return folder
        parent = os.path.dirname(folder)
        if parent == folder:
            return None
        folder = parent


def _manifest_path(folder):
    found = sorted(glob.glob(os.path.join(folder, "*" + MANIFEST_SUFFIX)))
    return found[-1] if found else None


def read_run(folder):
    """Identity of a run (name, job, dates, commit) and its warm start (load_model or None)."""
    manifest_path = _manifest_path(folder)
    manifest = {}
    if manifest_path:
        with open(manifest_path) as f:
            manifest = json.load(f)
    load_model = manifest.get("warm_start") if manifest else _config2_load_model(folder)
    if not is_warm_start(load_model):
        load_model = None
    name = (
        os.path.basename(manifest_path)[: -len(MANIFEST_SUFFIX)]
        if manifest_path
        else os.path.basename(folder)
    )
    return {
        "folder": folder,
        "name": name,
        "job_id": (manifest.get("slurm") or {}).get("job_id"),
        "host": manifest.get("host"),
        "created": manifest.get("created"),
        "finished": manifest.get("finished"),
        "commit": (manifest.get("git") or {}).get("commit"),
        "has_manifest": bool(manifest_path),
        "warm_start": load_model,
    }


def is_warm_start(load_model):
    """A load_model that loads something (parameters or chains) from some path."""
    return bool(
        load_model
        and load_model.get("load_from")
        and (load_model.get("parameters") or load_model.get("sampler"))
    )


def _config2_load_model(folder):
    path = os.path.join(folder, CONFIG2)
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        return json.load(f).get("load_model")


def apply_maps(path, maps):
    """path with the first matching OLD prefix replaced by NEW."""
    for old, new in maps:
        if path.startswith(old):
            return new + path[len(old) :]
    return path


def describe_state(path, checkpoint):
    """Kind of state a load_from path names, and where its metadata is (if any)."""
    if "_checkpoint.orbax" in path:
        return {"kind": "checkpoint", "epoch": checkpoint}
    if "_best.orbax" in path:
        state = {"kind": "keeper best"}
        folder = resolve_best_folder(path)
        if folder is None:
            return state
        root = path.partition("_best.orbax")[0] + "_best.orbax"
        state["state"] = os.path.relpath(folder, root)
        state.update(read_best_metadata(folder))
        return state
    if checkpoint:
        return {"kind": "checkpoint (via results json)", "epoch": checkpoint}
    return {"kind": "final state (results json)"}


def resolve_best_folder(path):
    """Folder with parameters/ inside a '<sim>_best.orbax' tree: missing levels
    take the first present mode of BEST_MODE_PREFERENCE, the last stage and the
    newest step, as the loader does. None if the tree is not on this machine."""
    path = path.rstrip("/")
    root = path.partition("_best.orbax")[0] + "_best.orbax"
    if not os.path.isdir(path):
        return None
    folder = path
    if folder == root:
        mode = next(
            (m for m in BEST_MODE_PREFERENCE if os.path.isdir(os.path.join(root, m))),
            None,
        )
        if mode is None:
            return None
        folder = os.path.join(root, mode)
    while not os.path.isdir(os.path.join(folder, "parameters")):
        sub = [x for x in os.listdir(folder) if os.path.isdir(os.path.join(folder, x))]
        stages = sorted(
            (x for x in sub if x.startswith("stage")), key=lambda x: int(x[5:])
        )
        steps = sorted((x for x in sub if x.isdigit()), key=int)
        if not (stages or steps):
            return None
        folder = os.path.join(folder, (stages or steps)[-1])
    return folder


def read_best_metadata(folder):
    """step, energy and vscore of a keeper best (empty if it has no metadata)."""
    path = os.path.join(folder, METADATA)
    if not os.path.isfile(path):
        return {}
    with open(path) as f:
        meta = json.load(f)
    return {
        k: meta[k] for k in ("mode", "stage", "step", "energy", "vscore") if k in meta
    }


def resolve_source(path):
    """Concrete path a load_from entry pointed to: orbax paths and files as they
    are; a folder or glob gives its newest results json, or the newest keeper
    best if the source run left none. None if nothing matches on this machine."""
    if ".orbax" in path:
        return path if os.path.exists(path.rstrip("/")) else None
    if not (os.path.isdir(path) or any(c in path for c in "*?[")):
        return path if os.path.exists(path) else None
    pattern = (
        os.path.join(path, "**", "*results*.json") if os.path.isdir(path) else path
    )
    matches = sorted(glob.glob(pattern, recursive=True), key=os.path.getmtime)
    if not matches and os.path.isdir(path):
        matches = sorted(
            glob.glob(os.path.join(path, "**", "*_best.orbax"), recursive=True),
            key=os.path.getmtime,
        )
    return matches[-1] if matches else None


def trace(path, maps=(), seen=None):
    """Lineage tree of the run that contains path: the run, and for each
    load_from entry the state it loaded and the lineage of its source run."""
    seen = set() if seen is None else seen
    folder = find_run_folder(path)
    if folder is None:
        raise FileNotFoundError(
            f"no run folder (manifest or config_files/) contains {path}"
        )
    run = read_run(folder)
    run["sources"] = []
    if folder in seen:
        run["cycle"] = True
        return run
    seen.add(folder)
    load_model = run["warm_start"] or {}
    checkpoint = load_model.get("checkpoint", 0)
    for recorded in load_model.get("load_from", []):
        source = {
            "recorded": recorded,
            "parameters": load_model.get("parameters"),
            "sampler": load_model.get("sampler"),
        }
        local = resolve_source(apply_maps(recorded, maps))
        if local is None:
            source["missing"] = True
        else:
            source["resolved"] = local
            source.update(describe_state(local, checkpoint))
            parent = find_run_folder(local)
            source["run"] = trace(parent, maps, seen) if parent else None
        run["sources"].append(source)
    return run


def format_tree(run, depth=0):
    """Readable lines of a lineage tree, the run first and its sources indented."""
    pad = "    " * depth
    job = f"job {run['job_id']}" if run.get("job_id") else "job ?"
    lines = [
        f"{pad}{run['name']}  [{job}, {run.get('host') or '?'}, created {run.get('created') or '?'}]"
    ]
    lines.append(f"{pad}  {run['folder']}")
    if not run["has_manifest"]:
        lines.append(f"{pad}  (no manifest: warm start read from {CONFIG2})")
    if run.get("cycle"):
        lines.append(f"{pad}  (already listed above)")
        return lines
    if not run["sources"]:
        lines.append(f"{pad}  cold start")
    for source in run["sources"]:
        loaded = (
            "+".join(k for k in ("parameters", "sampler") if source.get(k)) or "nothing"
        )
        if source.get("missing"):
            lines.append(
                f"{pad}  <- {source['recorded']}  ({loaded}; not on this machine, use --map)"
            )
            continue
        lines.append(f"{pad}  <- {_state_text(source)}  ({loaded})")
        if source["resolved"] != source["recorded"]:
            lines.append(f"{pad}     {source['recorded']} -> {source['resolved']}")
        if source.get("run"):
            lines.extend(format_tree(source["run"], depth + 1))
    return lines


def _state_text(source):
    text = source["kind"]
    if "epoch" in source:
        text += f" epoch {source['epoch']}"
    if "state" in source:
        text += f" {source['state']}"
    if "step" in source:
        text += f", step {source['step']}"
    if "energy" in source:
        text += f", E {source['energy']:.4f}"
    if "vscore" in source:
        text += f", V {source['vscore']:.4g}"
    return text


def _parse_map(text):
    old, sep, new = text.partition("=")
    if not sep or not old:
        raise argparse.ArgumentTypeError(f"--map needs OLD=NEW, got {text!r}")
    return old, new


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("path", help="run folder or any file inside it")
    parser.add_argument(
        "--map",
        action="append",
        type=_parse_map,
        default=[],
        metavar="OLD=NEW",
        help="rewrite a recorded path prefix (repeatable)",
    )
    parser.add_argument(
        "--json", action="store_true", help="print the lineage tree as JSON"
    )
    args = parser.parse_args(argv)
    try:
        tree = trace(args.path, args.map)
    except FileNotFoundError as e:
        print(e, file=sys.stderr)
        return 1
    print(json.dumps(tree, indent=2) if args.json else "\n".join(format_tree(tree)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
