#!/home/ihuarte/Escritorio/Ivan/NNs/.venv/bin/python
"""
Lineage of a run: from a run back through the warm starts it came from, with
the exact state each one loaded (logic in Hydra/lineage.py).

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
import json
import sys

from Hydra.lineage import format_tree, trace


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
