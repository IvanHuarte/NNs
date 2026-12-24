"""run_pipeline.py: a simulation and its post-processing in one job."""

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import run_pipeline  # noqa: E402
from launcher.postprocess import PRESETS  # noqa: E402

CONFIGS = [f"/job/{n}.json" for n in range(4)]


def write_run(root, name, configs=CONFIGS, finished="2026-12-24T12:00:00"):
    folder = root / "Size_4x4" / name
    folder.mkdir(parents=True)
    manifest = {
        "created": f"2026-12-24T11:00:00 {name}",
        "finished": finished,
        "configs": [{"path": path} for path in configs],
        "results_json": f"{folder}/results.json",
    }
    (folder / f"{name}_manifest.json").write_text(json.dumps(manifest))
    return str(folder)


def test_only_the_finished_runs_of_this_job(tmp_path):
    second, first = write_run(tmp_path, "b"), write_run(tmp_path, "a")
    write_run(tmp_path, "dead", finished=None)
    write_run(tmp_path, "other", configs=["/other/0.json"] * 4)
    runs = run_pipeline.finished_runs(str(tmp_path), CONFIGS)
    assert [run.folder for run in runs] == [first, second]


def test_commands_of_a_step():
    runs = [run_pipeline.FinishedRun(f"/r/{n}", f"/r/{n}/x.json") for n in (1, 2)]
    step = {"script": "autoplots/reeval.py", "args": ["{results}", "--samples", "8"]}
    commands = run_pipeline.step_commands(step, runs, "/r/")
    assert [c[2:] for c in commands] == [
        [f"/r/{n}/x.json", "--samples", "8"] for n in (1, 2)
    ]
    step = {"script": "autoplots/aplot.py", "args": ["{write_folder}F"], "each": "once"}
    (command,) = run_pipeline.step_commands(step, runs, "/r/")
    assert command[2:] == ["/r/F"]


@pytest.mark.parametrize(
    "step",
    [
        {"script": "missing.py"},
        {"args": []},
        {"script": "run_tool.py", "each": "always"},
        {"script": "run_tool.py", "args": ["{folder}"]},
        {"script": "run_tool.py", "args": ["{run}"], "each": "once"},
    ],
)
def test_wrong_steps(step):
    assert len(run_pipeline.step_problems([step])) == 1


def test_the_presets_of_the_launcher_can_run():
    steps = [preset.step() for preset in PRESETS.values() if preset.script]
    assert run_pipeline.step_problems(steps) == []


def test_a_failed_step_does_not_stop_the_next(tmp_path, monkeypatch):
    codes = iter([1, 0])
    calls = []
    monkeypatch.setattr(
        run_pipeline, "call", lambda command: calls.append(command) or next(codes)
    )
    step = {"script": "run_tool.py", "args": [], "each": "once"}
    assert run_pipeline.run_steps([step, step], [], str(tmp_path)) == 1
    assert len(calls) == 2


def test_the_exit_code_of_a_dead_simulation_is_kept(tmp_path, monkeypatch):
    (tmp_path / "config0.json").write_text(
        json.dumps({"write_folder_sim": str(tmp_path / "runs")})
    )
    (tmp_path / "postprocess.json").write_text('{"steps": []}')
    monkeypatch.setattr(run_pipeline, "call", lambda command: 143)
    files = [str(tmp_path / "config0.json")] * 4 + [str(tmp_path / "postprocess.json")]
    assert run_pipeline.main([x for f in files for x in ("-c", f)]) == 143
