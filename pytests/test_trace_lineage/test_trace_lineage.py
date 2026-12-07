"""
trace_lineage.py: from a run back through its warm starts, with the state each
one loaded. Built on a fake tree of run folders (no JAX needed).

    .venv/bin/python -m pytest pytests/test_trace_lineage -q
"""

import json
import os
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
sys.path.append(ROOT)
from Hydra.lineage import apply_maps, find_run_folder, format_tree, trace
from trace_lineage import main

COLD = {"parameters": False, "sampler": False, "checkpoint": 0, "load_from": []}


def make_run(
    base, name, *, warm_start=None, job_id="1", manifest=True, config2_load=None
):
    """A run folder <base>/<name>/UUID_x with a manifest (or only config_files/)."""
    folder = os.path.join(base, name, "UUID_x")
    os.makedirs(os.path.join(folder, "config_files"))
    if manifest:
        with open(os.path.join(folder, f"{name}_manifest.json"), "w") as f:
            json.dump(
                {
                    "created": "2026-12-01T00:00:00",
                    "host": "h",
                    "slurm": {"job_id": job_id},
                    "git": {"commit": "abc"},
                    "warm_start": warm_start,
                },
                f,
            )
    with open(os.path.join(folder, "config_files", "config2_Hydra.json"), "w") as f:
        json.dump({"selection": "S", "load_model": config2_load or COLD}, f)
    return folder


def make_best(
    folder, name, mode="best", stage="stage0", step=120, energy=-100.5, vscore=0.01
):
    best = os.path.join(folder, f"{name}_best.orbax", mode, stage)
    os.makedirs(os.path.join(best, "parameters"), exist_ok=True)
    os.makedirs(os.path.join(best, "metrics"), exist_ok=True)
    with open(os.path.join(best, "metrics", "metadata"), "w") as f:
        json.dump(
            {
                "mode": mode,
                "stage": 0,
                "step": step,
                "energy": energy,
                "vscore": vscore,
            },
            f,
        )
    return os.path.join(folder, f"{name}_best.orbax")


def make_checkpoint(folder, name, epoch=50):
    ckpt = os.path.join(folder, f"{name}_checkpoint.orbax")
    os.makedirs(os.path.join(ckpt, str(epoch)))
    return ckpt + "/"


@pytest.fixture
def chain(tmp_path):
    """A (cold) <- B (A's keeper best, stage0) <- C (B's checkpoint at epoch 50)."""
    a = make_run(tmp_path, "A", job_id="10")
    a_best = make_best(a, "A")
    b = make_run(
        tmp_path,
        "B",
        job_id="20",
        warm_start={
            "parameters": True,
            "sampler": False,
            "checkpoint": 0,
            "load_from": [a_best + "/best/stage0"],
        },
    )
    b_ckpt = make_checkpoint(b, "B")
    c = make_run(
        tmp_path,
        "C",
        job_id="30",
        warm_start={
            "parameters": True,
            "sampler": True,
            "checkpoint": 50,
            "load_from": [b_ckpt],
        },
    )
    return a, b, c


def test_run_folder_found_from_a_file_inside_it(chain):
    _, b, _ = chain
    inner = os.path.join(b, "B_checkpoint.orbax", "50")
    assert find_run_folder(inner) == b


def test_chain_back_to_the_cold_start(chain):
    a, b, c = chain
    tree = trace(c)
    assert tree["job_id"] == "30"
    (from_b,) = tree["sources"]
    assert (from_b["kind"], from_b["epoch"], from_b["sampler"]) == (
        "checkpoint",
        50,
        True,
    )
    assert from_b["run"]["folder"] == b
    (from_a,) = from_b["run"]["sources"]
    assert from_a["kind"] == "keeper best"
    assert (from_a["state"], from_a["step"], from_a["energy"]) == (
        os.path.join("best", "stage0"),
        120,
        -100.5,
    )
    assert from_a["run"]["folder"] == a and from_a["run"]["sources"] == []


def test_bare_best_orbax_takes_the_loader_choice(tmp_path):
    """A load_from with only <sim>_best.orbax: first present mode, last stage."""
    a = make_run(tmp_path, "A")
    make_best(a, "A", mode="best_vscore", stage="stage0", step=7)
    best = make_best(a, "A", mode="best_vscore", stage="stage1", step=9)
    b = make_run(
        tmp_path,
        "B",
        warm_start={"parameters": True, "checkpoint": 0, "load_from": [best]},
    )
    (source,) = trace(b)["sources"]
    assert (source["state"], source["step"]) == (
        os.path.join("best_vscore", "stage1"),
        9,
    )


def test_old_run_without_manifest_uses_config2(chain):
    a, _, _ = chain
    old = make_run(
        os.path.dirname(os.path.dirname(a)),
        "Old",
        manifest=False,
        config2_load={
            "parameters": True,
            "sampler": False,
            "checkpoint": 0,
            "load_from": [make_best(a, "A") + "/best"],
        },
    )
    tree = trace(old)
    assert not tree["has_manifest"]
    assert tree["sources"][0]["run"]["folder"] == a
    assert "no manifest" in "\n".join(format_tree(tree))


def test_load_model_that_loads_nothing_is_a_cold_start(tmp_path):
    a = make_run(tmp_path, "A")
    b = make_run(
        tmp_path,
        "B",
        warm_start={"parameters": False, "sampler": False, "load_from": [a]},
    )
    assert trace(b)["sources"] == []


def test_source_on_another_machine_is_reported_and_mapped(chain, tmp_path):
    a, _, _ = chain
    best = make_best(a, "A")
    remote = "/fs/cluster/root" + best[len(str(tmp_path)) :]
    b = make_run(
        tmp_path / "other",
        "B",
        warm_start={"parameters": True, "checkpoint": 0, "load_from": [remote]},
    )
    assert trace(b)["sources"][0]["missing"]
    mapped = trace(b, maps=[("/fs/cluster/root", str(tmp_path))])["sources"][0]
    assert mapped["run"]["folder"] == a


def test_folder_source_resolves_to_its_newest_results_json(tmp_path):
    a = make_run(tmp_path, "A", job_id="10")
    with open(os.path.join(a, "A_results.json"), "w") as f:
        json.dump({}, f)
    b = make_run(
        tmp_path,
        "B",
        warm_start={
            "parameters": True,
            "checkpoint": 0,
            "load_from": [os.path.join(tmp_path, "A")],
        },
    )
    (source,) = trace(b)["sources"]
    assert source["kind"] == "final state (results json)"
    assert source["run"]["job_id"] == "10"


def test_cycle_stops(tmp_path):
    a = make_run(tmp_path, "A")
    with open(os.path.join(a, "A_manifest.json")) as f:
        manifest = json.load(f)
    manifest["warm_start"] = {
        "parameters": True,
        "checkpoint": 0,
        "load_from": [make_best(a, "A")],
    }
    with open(os.path.join(a, "A_manifest.json"), "w") as f:
        json.dump(manifest, f)
    assert trace(a)["sources"][0]["run"]["cycle"]


def test_apply_maps_first_prefix_only():
    maps = [("/a/", "/x/"), ("/a/b/", "/y/")]
    assert apply_maps("/a/b/c", maps) == "/x/b/c"
    assert apply_maps("/z/c", maps) == "/z/c"


def test_cli_text_and_missing_run(chain, tmp_path, capsys):
    _, _, c = chain
    assert main([c]) == 0
    out = capsys.readouterr().out
    assert "checkpoint epoch 50" in out and "keeper best" in out and "cold start" in out
    assert main([str(tmp_path / "nothing")]) == 1
