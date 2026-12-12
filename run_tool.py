"""
Run one of the repository's tools (e.g. autoplots/reeval.py, autoplots/measure_correlations.py) as a pile job.

pile starts its script from the script's own folder and needs the .venv there, so the tools in autoplots/ cannot
be submitted directly. This entry point sits at the repository root and takes a JSON job file:

    {"script": "autoplots/reeval.py", "args": ["<results>.json", "--samples", "8192"]}

    pile -s run_tool.py -c tool.json -g 1 -J <name> -R <folder with config_files/tool.json>

The tool runs with this Python, from the repository root; its exit code is returned.
"""

import argparse
import json
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.abspath(__file__))


class ToolJobError(ValueError):
    """The job file does not name a tool of this repository."""


def tool_command(job):
    """[python, <repo>/<script>, *args] for a job dict {"script": ..., "args": [...]}."""
    script = os.path.normpath(os.path.join(REPO, job["script"]))
    if not script.startswith(REPO + os.sep) or not os.path.isfile(script):
        raise ToolJobError(
            f"script {job['script']!r} is not a file of the repository {REPO}"
        )
    args = job.get("args", [])
    if not all(isinstance(a, str) for a in args):
        raise ToolJobError(f"args must be strings, got {args!r}")
    return [sys.executable, script, *args]


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "-c",
        action="append",
        required=True,
        help="job JSON file (pile passes it as -c)",
    )
    a = ap.parse_args(argv)
    if len(a.c) != 1:
        raise ToolJobError(f"one job file expected, got {a.c}")
    command = tool_command(json.load(open(a.c[0])))
    print("[run_tool]", " ".join(command), flush=True)
    return subprocess.call(command, cwd=REPO)


if __name__ == "__main__":
    sys.exit(main())
