"""
A simulation and its post-processing in one job.

    run_pipeline.py -c config0.json -c config1_CM.json -c config2_Hydra.json \\
        -c config3_Hydra_NN.json -c postprocess.json

Runs VMC_simulation.py with the first four files and then the steps of
postprocess.json on the runs it finished, on the same GPUs. One job, so nothing
depends on another job and a step never sees a run that is still going.

    {"steps": [{"script": "autoplots/reeval.py",
                "args": ["{results}", "--samples", "8192"], "each": "run"}]}

"each": "run" repeats the step for every finished run (every size and sweep
point); "once" runs it a single time. Placeholders of the arguments:

    {run}           folder of the run (UUID_...), each = "run" only
    {results}       its results JSON, each = "run" only
    {write_folder}  write_folder_sim of config0

A step that fails does not stop the next ones; the exit code is that of the
simulation or, if it was 0, 1 when a step failed.
"""

import argparse
import glob
import json
import os
import re
import signal
import subprocess
import sys
from dataclasses import dataclass

from run_tool import REPO, ToolJobError, tool_command

N_CONFIGS = 4
RUN_PLACEHOLDERS = ("{run}", "{results}")
PLACEHOLDERS = (*RUN_PLACEHOLDERS, "{write_folder}")
EACH = ("run", "once")


class PipelineError(ValueError):
    """The pipeline cannot start: wrong files or wrong steps."""


@dataclass(frozen=True)
class FinishedRun:
    folder: str
    results: str


def step_problems(steps):
    """Every problem of the steps, as text; empty if they can run."""
    if not isinstance(steps, list):
        return [f"steps must be a list, got {type(steps).__name__}"]
    problems = []
    for number, step in enumerate(steps, start=1):
        where = f"step {number}"
        try:
            tool_command(step)
        except (ToolJobError, KeyError, TypeError) as exc:
            problems.append(f"{where}: {type(exc).__name__}: {exc}")
            continue
        each = step.get("each", "run")
        if each not in EACH:
            problems.append(f"{where}: each = {each!r}, expected one of {EACH}")
        used = {p for arg in step.get("args", []) for p in re.findall(r"\{\w+\}", arg)}
        for name in sorted(used - set(PLACEHOLDERS)):
            problems.append(f"{where}: unknown placeholder {name}")
        if each == "once":
            for name in sorted(used & set(RUN_PLACEHOLDERS)):
                problems.append(f'{where}: {name} needs each = "run"')
    return problems


def finished_runs(write_folder, config_paths):
    """The finished runs of the job that read config_paths, oldest first."""
    own = [os.path.abspath(path) for path in config_paths]
    runs = []
    pattern = os.path.join(glob.escape(write_folder), "**", "*_manifest.json")
    for path in glob.glob(pattern, recursive=True):
        with open(path) as file:
            manifest = json.load(file)
        if [config["path"] for config in manifest["configs"]] != own:
            continue
        results = manifest.get("results_json")
        if manifest["finished"] and results:
            runs.append((manifest["created"], os.path.dirname(path), results))
    return [FinishedRun(folder, results) for _, folder, results in sorted(runs)]


def step_commands(step, runs, write_folder):
    """The commands of a step: one per run, or a single one."""

    def command(values):
        args = step.get("args", [])
        for name, value in values.items():
            args = [arg.replace(name, value) for arg in args]
        return tool_command({"script": step["script"], "args": args})

    common = {"{write_folder}": write_folder}
    if step.get("each", "run") == "once":
        return [command(common)]
    return [
        command({**common, "{run}": run.folder, "{results}": run.results})
        for run in runs
    ]


def call(command):
    """Exit code of command; SIGTERM and SIGINT are passed on to it."""
    print("[run_pipeline]", " ".join(command), flush=True)
    process = subprocess.Popen(command, cwd=REPO)
    previous = {
        number: signal.signal(number, lambda n, _frame: process.send_signal(n))
        for number in (signal.SIGTERM, signal.SIGINT)
    }
    try:
        return process.wait()
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)


def run_steps(steps, runs, write_folder):
    """Run every step; the number of commands that failed."""
    n_failed = 0
    for step in steps:
        for command in step_commands(step, runs, write_folder):
            code = call(command)
            if code:
                n_failed += 1
                print(f"[run_pipeline] {step['script']} failed: exit code {code}")
    return n_failed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("-c", dest="files", action="append", required=True)
    files = parser.parse_args(argv).files
    if len(files) != N_CONFIGS + 1:
        raise PipelineError(f"four configs and postprocess.json expected, got {files}")
    *configs, postprocess = files
    with open(postprocess) as file:
        steps = json.load(file)["steps"]
    problems = step_problems(steps)
    if problems:
        raise PipelineError("; ".join(problems))
    with open(configs[0]) as file:
        write_folder = json.load(file)["write_folder_sim"]

    options = [item for path in configs for item in ("-c", path)]
    script = os.path.join(REPO, "VMC_simulation.py")
    code = call([sys.executable, script, *options])
    runs = finished_runs(write_folder, configs)
    print(f"[run_pipeline] exit code {code}, {len(runs)} finished run(s)", flush=True)
    if not runs:
        return code or 1
    n_failed = run_steps(steps, runs, write_folder)
    return code or int(n_failed > 0)


if __name__ == "__main__":
    sys.exit(main())
