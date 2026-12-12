"""run_tool.py: the pile entry point that runs a repository tool from a JSON job file."""

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import run_tool  # noqa: E402


def test_command_runs_the_repository_script_with_its_args():
    cmd = run_tool.tool_command(
        {"script": "autoplots/reeval.py", "args": ["a.json", "--samples", "8192"]}
    )
    assert cmd == [
        sys.executable,
        os.path.join(run_tool.REPO, "autoplots", "reeval.py"),
        "a.json",
        "--samples",
        "8192",
    ]


@pytest.mark.parametrize(
    "script", ["../outside.py", "autoplots/missing.py", "/usr/bin/env"]
)
def test_refuses_scripts_outside_the_repository(script):
    with pytest.raises(run_tool.ToolJobError):
        run_tool.tool_command({"script": script})


def test_main_returns_the_tool_exit_code(tmp_path):
    job = tmp_path / "tool.json"
    job.write_text(
        json.dumps({"script": "run_tool.py", "args": ["-c", str(job), "-c", str(job)]})
    )
    assert run_tool.main(["-c", str(job)]) == 1  # the inner call refuses two job files
