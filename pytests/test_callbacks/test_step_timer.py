"""
StepTimer: wall time per VMC step (median and p90) without the compilation
steps of every driver run.

Run (CPU is enough):
    JAX_PLATFORMS=cpu .venv/bin/python -m pytest pytests/test_callbacks -q
"""

import json
import os
import sys

import netket as nk
import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
sys.path.append(ROOT)
from Hydra.callback import Callback, StepTimer

STEP_TIMES = [(0, 10.0), (1, 11.0), (2, 13.0), (3, 14.0), (4, 15.5)]  # (step, clock)


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def drive(timer, clock, runs):
    """Call the timer as NetKet does at the given clock times: runs = [[(step, time)]]."""
    for run in runs:
        for step, now in run:
            clock.now = now
            assert timer(step, {}, None) is True


def test_compilation_steps_and_gaps_are_left_out():
    clock = FakeClock()
    timer = StepTimer(skip_first=2, clock=clock)
    run_1 = STEP_TIMES  # timed: steps 2, 3, 4 -> 2.0, 1.0, 1.5
    run_2 = [(0, 100.0), (1, 160.0), (2, 161.0)]  # new driver: only step 2 -> 1.0
    drive(timer, clock, [run_1, run_2])

    assert timer.durations == [2.0, 1.0, 1.5, 1.0]
    summary = timer.summary()
    assert summary["n_steps"] == 4
    assert summary["median_s_per_it"] == pytest.approx(1.25)
    assert summary["p90_s_per_it"] == pytest.approx(
        np.percentile([2.0, 1.0, 1.5, 1.0], 90)
    )
    assert summary["total_s"] == pytest.approx(5.5)


def test_no_timed_step_gives_empty_summary():
    summary = StepTimer().summary()
    assert summary == {
        "n_steps": 0,
        "median_s_per_it": None,
        "p90_s_per_it": None,
        "total_s": 0.0,
    }


def test_writes_every_save_every_and_at_the_end(tmp_path):
    path = tmp_path / "sim_timing.json"
    clock = FakeClock()
    timer = StepTimer(out_path=str(path), save_every=3, skip_first=1, clock=clock)
    drive(timer, clock, [STEP_TIMES[:3]])
    assert json.loads(path.read_text())["n_steps"] == 2  # written at the 3rd call

    drive(timer, clock, [STEP_TIMES[3:]])
    timer.finalize()
    assert json.loads(path.read_text()) == timer.summary()
    assert timer.summary()["n_steps"] == 4
    assert not os.path.exists(str(path) + ".tmp")


def test_factory_adds_the_timer_unless_disabled(tmp_path):
    objects, functions = Callback(
        {"keeper": False}, sim_label_folder=str(tmp_path / "s")
    )
    timers = [o for o in objects if isinstance(o, StepTimer)]
    assert len(timers) == 1 and timers[0] in functions
    assert timers[0].out_path == str(tmp_path / "s") + "_timing.json"

    objects, _ = Callback({"keeper": False, "timer": False})
    assert not any(isinstance(o, StepTimer) for o in objects)


def test_times_a_netket_driver():
    hi = nk.hilbert.Spin(s=1 / 2, N=6)
    H = nk.operator.Ising(hi, nk.graph.Chain(6, pbc=True), h=1.0)
    vstate = nk.vqs.MCState(
        nk.sampler.MetropolisLocal(hi, n_chains=8), nk.models.RBM(alpha=1), n_samples=64
    )
    driver = nk.driver.VMC_SR(
        H.to_jax_operator(),
        nk.optimizer.Sgd(0.01),
        variational_state=vstate,
        diag_shift=0.01,
    )
    timer = StepTimer(skip_first=2)
    driver.run(6, out=None, callback=timer, show_progress=False)
    driver.run(4, out=None, callback=timer, show_progress=False)  # same driver goes on

    assert len(timer.durations) == 4 + 4  # steps 2-5, then 6-9 (6 follows 5)
    assert all(d > 0 for d in timer.durations)
