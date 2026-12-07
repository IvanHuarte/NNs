"""
mail_finished_runs.py: one mail per finished run (subject, report, image
attachments), never twice. Nothing is sent: SMTP is replaced by a recorder.

    .venv/bin/python -m pytest pytests/test_trace_lineage -q
"""

import json
import os
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
sys.path.append(ROOT)
sys.path.append(os.path.dirname(__file__))
from test_source_history import write_trace
from test_trace_lineage import make_run

import mail_finished_runs as mfr


def finish(folder, name, *, job_id, finished="2026-12-07T10:00:00"):
    """Stamp the manifest of a run as finished, with timing and a results json."""
    results = os.path.join(folder, f"{name}_results.json")
    with open(results, "w") as f:
        json.dump(
            {
                "results": {
                    "E_best": -100.25,
                    "vscore": 0.01,
                    "best_step": 40,
                    "keeper": {
                        "bests": {
                            "best": [
                                {
                                    "stage": 0,
                                    "energy": -100.25,
                                    "vscore": 0.01,
                                    "step": 40,
                                }
                            ]
                        }
                    },
                }
            },
            f,
        )
    path = os.path.join(folder, f"{name}_manifest.json")
    with open(path) as f:
        manifest = json.load(f)
    manifest.update(
        finished=finished,
        exit="Finished",
        results_json=results,
        slurm={"job_id": job_id},
        timing={
            "median_s_per_it": 2.0,
            "p90_s_per_it": 3.0,
            "n_steps": 50,
            "total_s": 100,
        },
    )
    with open(path, "w") as f:
        json.dump(manifest, f)
    with open(os.path.join(folder, "config_files", "config2_Hydra.json"), "w") as f:
        json.dump({"selection": f"Sel{name}", "load_model": {"load_from": []}}, f)
    with open(os.path.join(folder, f"Callback_{name}.jpeg"), "wb") as f:
        f.write(b"\xff\xd8 fake")
    write_trace(folder, name, 50)


@pytest.fixture
def roots(tmp_path):
    cesga = tmp_path / "cesga"
    done = make_run(cesga, "A")
    finish(done, "A", job_id="123")
    make_run(cesga, "Running")  # no "finished": never mailed
    return {"cesga": str(cesga)}


def test_subject_body_and_attachment(roots):
    ((cluster, path, manifest),) = mfr.finished_runs(roots)
    msg = mfr.build_mail(cluster, path, manifest, "me", "me")
    assert msg["Subject"] == "cesga(123):SelA finished!!"
    body = msg.get_body().get_content()
    assert "E -100.2500" in body and "step 40" in body and "cold start" in body
    assert "median 2.0 s/it" in body and "E50" in body
    assert [p.get_filename() for p in msg.iter_attachments()] == ["Callback_A.jpeg"]


def test_mailed_once(roots, tmp_path, monkeypatch):
    sent = []
    monkeypatch.setattr(mfr, "ROOTS", roots)
    monkeypatch.setattr(mfr, "load_config", lambda: {"from": "me", "to": "me"})
    monkeypatch.setattr(mfr, "send", lambda msg, config: sent.append(msg["Subject"]))
    state = str(tmp_path / "sent.json")
    assert mfr.main(["--state", state]) == 0
    assert mfr.main(["--state", state]) == 0
    assert sent == ["cesga(123):SelA finished!!"]


def test_mark_sent_sends_nothing(roots, tmp_path, monkeypatch):
    sent = []
    monkeypatch.setattr(mfr, "ROOTS", roots)
    monkeypatch.setattr(mfr, "load_config", lambda: {"from": "me", "to": "me"})
    monkeypatch.setattr(mfr, "send", lambda msg, config: sent.append(msg))
    state = str(tmp_path / "sent.json")
    assert mfr.main(["--state", state, "--mark-sent"]) == 0
    assert mfr.main(["--state", state]) == 0
    assert sent == []


def test_failed_send_is_retried(roots, tmp_path, monkeypatch):
    def refuse(msg, config):
        raise OSError("no route")

    monkeypatch.setattr(mfr, "ROOTS", roots)
    monkeypatch.setattr(mfr, "load_config", lambda: {"from": "me", "to": "me"})
    monkeypatch.setattr(mfr, "send", refuse)
    state = str(tmp_path / "sent.json")
    assert mfr.main(["--state", state]) == 1
    assert not os.path.exists(state) or json.load(open(state)) == {}


def test_recorded_cluster_paths_map_to_the_local_copy(tmp_path):
    maps = mfr.path_maps({"agustina": str(tmp_path)})
    assert maps == (
        (
            "/fs/agustina/ihuarte/Escritorio/Ivan/NNs/Simulations_claude_cluster/",
            str(tmp_path) + "/",
        ),
    )


def test_run_in_two_copies_is_mailed_once_under_its_host(tmp_path):
    for copy in ("garmonegro", "agustina"):
        folder = make_run(tmp_path / copy, "A")
        finish(folder, "A", job_id="501535")
        path = os.path.join(folder, "A_manifest.json")
        manifest = json.load(open(path))
        manifest["host"] = "agpul04"
        json.dump(manifest, open(path, "w"))
    roots = {
        "garmonegro": str(tmp_path / "garmonegro"),
        "agustina": str(tmp_path / "agustina"),
    }
    runs = list(mfr.finished_runs(roots))
    assert [r[0] for r in runs] == ["agustina"]
    assert "/agustina/" in runs[0][1]  # the copy of the cluster that ran it


def test_cluster_from_host():
    assert mfr.cluster_of({"host": "c208-3"}, "x") == "cesga"
    assert mfr.cluster_of({"host": "a100-19"}, "x") == "cesga"
    assert mfr.cluster_of({"host": "g010.threekay"}, "x") == "garmonegro"
    assert mfr.cluster_of({"host": "laptop"}, "x") == "x"


def test_old_state_keyed_by_path_still_counts(tmp_path):
    state = tmp_path / "sent.json"
    state.write_text(json.dumps({"/some/copy/run_manifest.json": "t"}))
    assert mfr.load_state(str(state)) == {"run_manifest.json": "t"}


def test_mail_body_is_compact(roots):
    ((cluster, path, manifest),) = mfr.finished_runs(roots)
    body = mfr.build_mail(cluster, path, manifest, "me", "me").get_body().get_content()
    assert max(len(line) for line in body.splitlines()) < 120
    assert "SelA  [cesga 123]  cold start" in body


def test_lineage_plot_drawn_for_a_warm_start_without_it(tmp_path):
    from test_source_history import warm
    from test_trace_lineage import make_checkpoint

    copy = tmp_path / "cesga"
    source = make_run(copy, "S")
    write_trace(source, "S", 80)
    run = make_run(
        copy,
        "R",
        warm_start=warm(make_checkpoint(source, "S", epoch=50), checkpoint=50),
    )
    finish(run, "R", job_id="7")
    ((cluster, path, manifest),) = [
        r
        for r in mfr.finished_runs({"cesga": str(copy)})
        if r[2]["slurm"]["job_id"] == "7"
    ]
    msg = mfr.build_mail(cluster, path, manifest, "me", "me")
    names = [p.get_filename() for p in msg.iter_attachments()]
    assert "Callback_R_lineage.jpeg" in names
    assert "Lineage plot drawn here" in msg.get_body().get_content()
    again = mfr.build_mail(
        cluster, path, manifest, "me", "me"
    )  # already there: not redrawn
    assert "Lineage plot drawn here" not in again.get_body().get_content()
