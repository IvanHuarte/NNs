"""
Run manifest (Hydra/run_manifest.py) and registry of runs (query_runs.py).

Run (CPU is enough):
    JAX_PLATFORMS=cpu .venv/bin/python -m pytest pytests/test_run_manifest -q
"""

import hashlib
import json
import os
import sys

import jax
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
sys.path.append(ROOT)
import query_runs
from Hydra import run_manifest
from Hydra.run_manifest import collect_manifest, update_manifest, write_manifest

LOAD_MODEL = {
    "parameters": True,
    "sampler": False,
    "checkpoint": 0,
    "load_from": ["/runs/a_best.orbax/best"],
}


@pytest.fixture
def configs(tmp_path):
    paths = []
    for i in range(4):
        path = tmp_path / f"config{i}.json"
        path.write_text(json.dumps({"selection": f"entry{i}"}))
        paths.append(str(path))
    return paths


def manifest(configs, **kwargs):
    return collect_manifest(
        configs, 7, network_dtype="float32", matmul_precision="highest", **kwargs
    )


def test_collects_what_reruns_the_point(configs, monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "12118002")
    m = manifest(configs, load_model=LOAD_MODEL)

    assert m["finished"] is None
    assert m["seed"] == 7
    assert m["precision"] == {"network_dtype": "float32", "matmul_precision": "highest"}
    assert [c["sha256"] for c in m["configs"]] == [
        hashlib.sha256(open(p, "rb").read()).hexdigest() for p in configs
    ]
    assert m["versions"]["jax"] == jax.__version__
    assert m["devices"]["count"] == jax.device_count()
    assert m["slurm"]["job_id"] == "12118002"
    assert m["warm_start"] == LOAD_MODEL
    # the tests run inside the repository
    assert len(m["git"]["commit"]) == 40 and isinstance(m["git"]["dirty"], bool)


def test_no_warm_start_and_no_slurm(configs, monkeypatch):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    m = manifest(configs, load_model=None)
    assert m["warm_start"] is None
    assert m["slurm"]["job_id"] is None


def test_without_git_repository(configs, tmp_path, monkeypatch):
    monkeypatch.setattr(run_manifest, "REPOSITORY", str(tmp_path))
    assert manifest(configs)["git"] == {"commit": None, "branch": None, "dirty": None}


def test_written_at_start_and_completed_at_end(configs, tmp_path):
    path = str(tmp_path / "sim_manifest.json")
    write_manifest(path, manifest(configs))
    assert json.load(open(path))["finished"] is None

    timing = {"n_steps": 10, "median_s_per_it": 1.5, "p90_s_per_it": 2.0, "total_s": 16}
    update_manifest(path, exit="Simulation finished with success", timing=timing)
    m = json.load(open(path))
    assert m["finished"] and m["timing"] == timing and m["seed"] == 7
    assert not os.path.exists(path + ".tmp")


# ----------------------------------------------------------------------------
# Registry


def write_run(folder, job_id, finished=True, median=1.25):
    os.makedirs(folder, exist_ok=True)
    m = {
        "created": "2026-12-02T10:00:00+01:00",
        "finished": "2026-12-02T12:00:00+01:00" if finished else None,
        "git": {"commit": "a" * 40, "branch": "dev", "dirty": False},
        "seed": 3,
        "precision": {"network_dtype": "float64", "matmul_precision": "highest"},
        "devices": {"count": 2, "kinds": ["NVIDIA A100"]},
        "slurm": {"job_id": job_id},
        "host": "node7",
        "warm_start": None,
    }
    if finished:
        m["timing"] = {"median_s_per_it": median, "p90_s_per_it": 2.0}
    path = os.path.join(folder, f"run{job_id}_manifest.json")
    with open(path, "w") as f:
        json.dump(m, f)
    return path


@pytest.fixture
def registry(tmp_path):
    sims = tmp_path / "Simulations"
    write_run(str(sims / "CvT3"), "101")
    write_run(str(sims / "ViT2D"), "102", finished=False)
    write_run(str(sims / "pile" / "9"), "103")  # never searched
    trabajos = tmp_path / "trabajos.tsv"
    trabajos.write_text(
        "fecha\thost\tjobid\tagente\tnombre\tgpus\tnotas\n"
        "2026-12-02\tcesga\t101\t0\tc8_CvT3OH221_0\t2\tronda 21\n"
        "2026-12-02\tcesga\t104\t1\tc8_ViT2DOH221_1\t2\tsin manifest\n"
    )
    return str(sims), str(trabajos)


def test_registry_joins_the_job_log(registry):
    sims, trabajos = registry
    rows = query_runs.build_rows([sims], trabajos)
    assert [r["jobid"] for r in rows] == ["101", "102"]
    cvt = rows[0]
    assert (cvt["host"], cvt["agente"], cvt["nombre"]) == (
        "cesga",
        "0",
        "c8_CvT3OH221_0",
    )
    assert cvt["median_s_it"] == "1.25" and cvt["commit"] == "a" * 10
    assert rows[1]["nombre"] == "" and rows[1]["finished"] == ""


def test_registry_filters(registry):
    sims, trabajos = registry
    assert [r["jobid"] for r in query_runs.build_rows([sims], trabajos, job="102")] == [
        "102"
    ]
    unfinished = query_runs.build_rows([sims], trabajos, unfinished=True)
    assert [r["jobid"] for r in unfinished] == ["102"]
    by_name = query_runs.build_rows([sims], trabajos, name="CvT3OH")
    assert [r["jobid"] for r in by_name] == ["101"]
    all_jobs = query_runs.build_rows([sims], trabajos, all_jobs=True)
    assert [r["jobid"] for r in all_jobs] == ["101", "102", "104"]


def test_registry_without_job_log(registry, tmp_path, capsys):
    sims, _ = registry
    query_runs.main([sims, "--trabajos", str(tmp_path / "missing.tsv")])
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].split("\t") == list(query_runs.COLUMNS)
    assert len(lines) == 3
