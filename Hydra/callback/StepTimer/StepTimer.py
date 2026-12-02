"""
Wall time per VMC step, summarised by its median and 90th percentile.

Every schedule period runs a new NetKet driver, whose first steps include the
XLA compilation: the first `skip_first` steps of every driver run are left
out, and so is the gap between two runs (stage changes, phase statistics).
Median and p90 are robust to the rare slow steps (keeper writes, swaps).

Every `save_every` steps, on a crash and at the end the statistics are written
to <prefix>_timing.json, so a running job can be followed; `summary()` gives
them for the results JSON.
"""

import json
import os
import time

import numpy as np


class StepTimer:
    """
    Args:
        out_path: JSON file of the statistics (None: memory only).
        save_every: steps between two writes of out_path.
        skip_first: steps left out at the start of every driver run
            (compilation); at least 1, since the first step of a run has
            no previous step to be timed from.
        clock: function giving the time in seconds (tests pass a fake one).
    """

    def __init__(
        self, out_path=None, save_every=50, skip_first=2, clock=time.perf_counter
    ):
        self.out_path = out_path
        self.clock = clock
        self.save_every = max(1, int(save_every))
        self.skip_first = max(1, int(skip_first))
        self.durations = []  # seconds per timed step
        self._previous = None  # (driver step, time) of the previous call
        self._n_calls = 0

    def __call__(self, step, log_data, driver):
        """NetKet callback: records the time since the previous step of the same run."""
        now = self.clock()
        previous, self._previous = self._previous, (step, now)
        same_run = previous is not None and step == previous[0] + 1
        if same_run and step >= self.skip_first:
            self.durations.append(now - previous[1])
        self._n_calls += 1
        if self.out_path and self._n_calls % self.save_every == 0:
            self.write()
        return True

    def summary(self):
        """n_steps, median_s_per_it, p90_s_per_it and total_s of the timed steps."""
        durations = np.asarray(self.durations, float)
        if durations.size == 0:
            return {
                "n_steps": 0,
                "median_s_per_it": None,
                "p90_s_per_it": None,
                "total_s": 0.0,
            }
        return {
            "n_steps": int(durations.size),
            "median_s_per_it": float(np.median(durations)),
            "p90_s_per_it": float(np.percentile(durations, 90)),
            "total_s": float(durations.sum()),
        }

    def write(self):
        """Write the summary to out_path (replaced atomically)."""
        if not self.out_path:
            return
        tmp = self.out_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.summary(), f, indent=2)
        os.replace(tmp, self.out_path)

    def flush(self, wait=True):
        """Hook of VMC_simulation.train on a crash."""
        self.write()

    def finalize(self):
        """Hook of VMC_simulation.train at the end of the training."""
        self.write()
        timing = self.summary()
        if timing["n_steps"]:
            print(
                f"s/it: median {timing['median_s_per_it']:.4g}, "
                f"p90 {timing['p90_s_per_it']:.4g} over {timing['n_steps']} steps "
                "(compilation excluded)"
            )
