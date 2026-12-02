"""
BestIterKeeper "pareto" mode: the states not dominated in (energy, vscore),
bounded in number, on disk with an index, without changing the other modes.

Run (CPU is enough):
    JAX_PLATFORMS=cpu .venv/bin/python -m pytest pytests/test_callbacks -q
"""

import json
import os
import sys

import numpy as np
import orbax.checkpoint as ocp
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
sys.path.append(ROOT)
from test_keeper_orbax import N, Recorder, flat, make_driver

from Hydra.callback.BestIterKeeper import BestIterKeeper
from Hydra.callback.BestIterKeeper.BestIterKeeper import _ParetoFront, dominates
from Hydra.NN.utils import resolve_best_orbax


def rec(step, energy, vscore):
    return {
        "step": step,
        "energy": energy,
        "vscore": vscore,
        "variance": vscore,
        "local_step": step,
        "stage": 0,
    }


def without_path(entries):
    return [{k: v for k, v in e.items() if k != "path"} for e in entries]


def front_steps(front):
    return [m["step"] for m in front.members]


def non_dominated(records):
    return sorted(
        (r for r in records if not any(dominates(o, r) for o in records)),
        key=lambda r: r["energy"],
    )


# ----------------------------------------------------------------------------
# The front


def test_dominance():
    assert dominates(rec(0, -2.0, 0.1), rec(1, -1.0, 0.2))
    assert dominates(rec(0, -2.0, 0.2), rec(1, -1.0, 0.2))  # better in one only
    assert not dominates(rec(0, -2.0, 0.3), rec(1, -1.0, 0.2))  # a trade-off
    assert not dominates(rec(0, -1.0, 0.2), rec(1, -1.0, 0.2))  # equal


def test_offer_keeps_the_non_dominated_states():
    front = _ParetoFront(size=8, c=8.0)
    copies = []

    def host_copy():
        copies.append(1)
        return "params"

    assert front.offer(rec(0, -1.0, 0.5), host_copy)
    assert front.offer(rec(1, -1.2, 0.6), host_copy)  # lower E, higher V: both stay
    assert front.offer(rec(2, -1.1, 0.4), host_copy)  # dominates step 0
    assert not front.offer(rec(3, -1.0, 0.7), host_copy)  # dominated
    assert not front.offer(rec(4, -1.1, 0.4), host_copy)  # equal to a member
    assert front_steps(front) == [1, 2]  # sorted by energy
    assert sorted(front.pending) == [1, 2] and len(copies) == 3


def test_bounded_front_keeps_both_ends():
    front = _ParetoFront(size=3, c=8.0)
    # energy and log vscore evenly spread, except step 2 close to step 1
    points = [(-4.0, 1e-1), (-3.0, 1e-2), (-2.9, 0.9e-2), (-2.0, 1e-3)]
    for step, (energy, vscore) in enumerate(points):
        front.offer(rec(step, energy, vscore), lambda: "params")
    assert len(front.members) == 3
    assert front_steps(front)[0] == 0 and front_steps(front)[-1] == 3  # the ends
    assert set(front.pending) == set(front_steps(front))


def test_size_and_primary_are_checked():
    H, _, _ = make_driver()
    with pytest.raises(ValueError, match="at least 2"):
        _ParetoFront(size=1, c=8.0)
    with pytest.raises(ValueError, match="cannot be the primary"):
        BestIterKeeper(10, H, N, mode=["pareto", "best"])


# ----------------------------------------------------------------------------
# In the keeper


def run(tmp_path, steps=12, stage_epochs=None, pareto_size=50):
    """A run with two keepers: with and without the pareto mode."""
    H, _, driver = make_driver()
    plain = BestIterKeeper(
        steps,
        H,
        N,
        mode=["best", "best_energy"],
        start_fraction=-1.0,
        orbax_path=str(tmp_path / "plain_best.orbax"),
        save_every=3,
        stage_epochs=stage_epochs,
    )
    keeper = BestIterKeeper(
        steps,
        H,
        N,
        mode=["best", "best_energy", "pareto"],
        start_fraction=-1.0,
        orbax_path=str(tmp_path / "sim_best.orbax"),
        save_every=3,
        stage_epochs=stage_epochs,
        pareto_size=pareto_size,
    )
    recorder = Recorder()
    return H, driver, plain, keeper, recorder


def records_of(recorder, lo, hi):
    out = []
    for step in range(lo, hi):
        energy, variance = recorder.E[step], recorder.var[step]
        out.append(rec(step, energy, N * variance / energy**2))
    return out


def test_front_on_disk_and_other_modes_unchanged(tmp_path):
    _, driver, plain, keeper, recorder = run(tmp_path)
    driver.run(
        12,
        out=None,
        callback=[recorder, plain.update, keeper.update],
        show_progress=False,
    )
    plain.finalize()
    keeper.finalize()

    expected = [r["step"] for r in non_dominated(records_of(recorder, 0, 12))]
    assert front_steps(keeper.pareto) == expected
    for mode in ("best", "best_energy"):
        assert keeper.trackers[mode].best["step"] == plain.trackers[mode].best["step"]

    folder = tmp_path / "sim_best.orbax" / "pareto"
    index = json.loads((folder / "front.json").read_text())
    assert [m["step"] for m in index] == expected
    assert sorted(p.name for p in folder.iterdir() if p.is_dir()) == sorted(
        str(s) for s in expected
    )
    for member in index:
        params = ocp.PyTreeCheckpointer().restore(
            os.path.join(member["path"], "parameters")
        )
        np.testing.assert_array_equal(
            flat(params), flat(recorder.params[member["step"]])
        )

    summary = keeper.summary()
    assert [e["step"] for e in summary["pareto"]] == expected
    assert all(e["stage"] == 0 and e["mode"] == "pareto" for e in summary["pareto"])
    assert without_path(summary["best"]) == without_path(plain.summary()["best"])
    with pytest.raises(ValueError, match="several states"):
        keeper.restore(None, mode="pareto")


def test_members_that_leave_are_removed_from_disk(tmp_path):
    _, driver, _, keeper, recorder = run(tmp_path, pareto_size=2)
    driver.run(12, out=None, callback=[recorder, keeper.update], show_progress=False)
    keeper.finalize()

    folder = tmp_path / "sim_best.orbax" / "pareto"
    kept = front_steps(keeper.pareto)
    assert len(kept) <= 2
    assert sorted(p.name for p in folder.iterdir() if p.is_dir()) == sorted(
        map(str, kept)
    )
    # load_from resolves the pareto folder to one of its members
    assert os.path.basename(resolve_best_orbax(str(folder))) in map(str, kept)


def test_one_front_per_stage(tmp_path):
    _, driver, _, keeper, recorder = run(tmp_path, steps=12, stage_epochs=[6, 6])
    driver.run(6, out=None, callback=[recorder, keeper.update], show_progress=False)
    keeper.new_stage(1)
    driver.run(6, out=None, callback=[recorder, keeper.update], show_progress=False)
    keeper.finalize()

    history = keeper.summary()["pareto"]
    for stage, (lo, hi) in enumerate([(0, 6), (6, 12)]):
        expected = [r["step"] for r in non_dominated(records_of(recorder, lo, hi))]
        assert [e["step"] for e in history if e["stage"] == stage] == expected
        index = json.loads(
            (
                tmp_path / "sim_best.orbax" / "pareto" / f"stage{stage}" / "front.json"
            ).read_text()
        )
        assert [m["step"] for m in index] == expected
