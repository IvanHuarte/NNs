"""
Source history of a warm-started run (Hydra/lineage.py: read_trace,
source_history) and the combined callback plot (dump_lineage_callback).

    JAX_PLATFORMS=cpu .venv/bin/python -m pytest pytests/test_trace_lineage -q
"""

import json
import os
import sys
from types import SimpleNamespace

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
sys.path.append(ROOT)
sys.path.append(os.path.dirname(__file__))
from test_trace_lineage import make_best, make_checkpoint, make_run

from Hydra.lineage import read_trace, source_history


def write_trace(folder, name, n_steps, e0=-10.0):
    """<name>_trace.txt with energy e0 - step and variance 1 at every step."""
    with open(os.path.join(folder, f"{name}_trace.txt"), "w") as f:
        f.write("# step stage local_step energy variance vscore\n")
        for s in range(n_steps):
            f.write(f"{s} 0 {s} {e0 - s} 1.0 0.01\n")


def warm(load_from, checkpoint=0):
    return {
        "parameters": True,
        "sampler": False,
        "checkpoint": checkpoint,
        "load_from": [load_from],
    }


def test_read_trace_columns(tmp_path):
    a = make_run(tmp_path, "A")
    write_trace(a, "A", 3)
    trace = read_trace(a)
    assert trace["step"] == [0, 1, 2]
    assert trace["energy"] == [-10.0, -11.0, -12.0]
    assert read_trace(make_run(tmp_path, "B")) is None


def test_history_cut_at_the_loaded_checkpoint(tmp_path):
    a = make_run(tmp_path, "A")
    write_trace(a, "A", 100)
    b = make_run(
        tmp_path, "B", warm_start=warm(make_checkpoint(a, "A", epoch=50), checkpoint=50)
    )
    history = source_history(b)
    assert history["loaded_step"] == 50
    assert history["step"][-1] == 50 and len(history["energy"]) == 51
    assert history["kind"] == "checkpoint"


def test_history_cut_at_the_keeper_best_step(tmp_path):
    a = make_run(tmp_path, "A")
    write_trace(a, "A", 200)
    b = make_run(
        tmp_path, "B", warm_start=warm(make_best(a, "A", step=120) + "/best/stage0")
    )
    assert source_history(b)["step"][-1] == 120


def test_history_of_a_results_json_stops_at_its_best_step(tmp_path):
    a = make_run(tmp_path, "A")
    write_trace(a, "A", 80)
    results = os.path.join(a, "A_results.json")
    with open(results, "w") as f:
        json.dump({"results": {"best_step": 70}}, f)
    b = make_run(tmp_path, "B", warm_start=warm(results))
    assert source_history(b)["loaded_step"] == 70


def test_no_history_for_cold_start_or_missing_trace(tmp_path):
    a = make_run(tmp_path, "A")
    assert source_history(a) is None
    b = make_run(tmp_path, "B", warm_start=warm(make_best(a, "A")))
    assert source_history(b) is None  # A has no trace


def test_lineage_plot_written(tmp_path):
    from Hydra.callback.utils import dump_lineage_callback

    a = make_run(tmp_path, "A")
    write_trace(a, "A", 60)
    b = make_run(
        tmp_path, "B", warm_start=warm(make_checkpoint(a, "A", epoch=50), checkpoint=50)
    )
    n = 20
    log = {
        "Energy": {
            "Mean": -60.0 - np.arange(n),
            "Variance": np.ones(n),
            "Sigma": 0.1 * np.ones(n),
        }
    }
    ed = SimpleNamespace(E_ref=None, E_global=None, E_irrep=None, irrep=None)
    labels = SimpleNamespace(title="B", sim="B")
    path = dump_lineage_callback(
        log, ed=ed, labels=labels, write_folder=b + "/", size=(2, 2), best_step=5
    )
    assert path == b + "/Callback_B_lineage.jpeg" and os.path.getsize(path) > 0
    cold = make_run(tmp_path, "C")
    assert (
        dump_lineage_callback(
            log, ed=ed, labels=labels, write_folder=cold + "/", size=(2, 2)
        )
        is None
    )
