"""
Best states of a VMC run, kept on disk with orbax instead of in VRAM.

Several criteria ("modes") can run at the same time; each one keeps its own
best state per stage (Hydra eon):

    best_energy   lowest energy among the states with vscore < vscore_max and,
                  if variance_rel_max = k is set, variance <= k * median variance
                  of the previous `variance_window` steps of the stage (drops the
                  noisy single-batch lows of a fluctuation; an absolute vscore
                  bound depends on size and model). If no state has passed the
                  bounds yet, the lowest energy.
    best_vscore   lowest vscore among the states whose energy is within
                  `vscore_window` (relative, default 1 %) of the lowest energy
                  of the stage (any eigenstate has vscore ~ 0, also a high one).
                  Both the candidates and that lowest energy must pass the
                  best_energy bounds (vscore_max, variance_rel_max): a variance
                  spike gives a spuriously low single-batch energy, which would
                  move the energy front and replace a sane state by the spike
    best          lowest joint score  S = E + |E| * V / c   (see below)
    always        the last state (debug)
    pareto        the states of the stage that no other dominates in
                  (energy, vscore), at most `pareto_size` (see below); it
                  keeps a set, so it cannot be the primary mode

Valid states
------------
Only physical estimates enter any mode: finite energy and variance, and
|E| <= sum_k ||h_k|| (H = sum_k h_k, a bound no state can exceed). A run
that diverges (NaN, E ~ -1e60) never replaces a best, and a stage that is
invalid from its first step keeps no best at all.

Pareto front ("pareto")
-----------------------
E and V compete: a state is better than another only if it dominates it (no
worse in both, better in one). The front keeps every valid, eligible state
that no other dominates; variance_rel_max applies, vscore_max does not (the
front is the trade-off itself). With more than `pareto_size` members, the
interior one with the smallest crowding distance (energy and log V, each over
its range along the front) leaves; the two ends always stay. The members are
candidates to re-evaluate with fresh samples, not results: the best point of
a noisy series is biased low.

    <sim>_best.orbax/pareto[/stage<k>]/<step>/{parameters, sampler_state, metrics}
    <sim>_best.orbax/pareto[/stage<k>]/front.json   (members sorted by energy)

The members are written synchronously at each write of the keeper; front.json
is replaced after the new members are complete and before the folders of the
members that left are removed.

Joint score ("best")
--------------------
For a state close to an eigenstate E - E0 ~ Var / Delta: energy and variance
are two estimates of the same error. In relative terms the variance estimate
is eps_V = V / c, with V = N Var / E^2 the V-score (size intensive, model
independent). S = E + |E| eps_V = E + N Var / (c |E|) adds both evidences
in energy units, so

    - a small rise of E is accepted if V drops enough  (|E| dV / c > dE)
    - a big drop of E is accepted even if V rises a bit.

c was calibrated on J1J2 4x4/6x6 runs against ED (eps = (E - E0)/|E|):
V/eps = 5-16, median ~8 for converged states. Optional noise margin:
a candidate must beat the best score by z * sigma_dE, with
sigma_dE = sqrt((Var + Var_best) / Ns) (z = 0 by default).

Storage
-------
On every new best only a host (CPU RAM) copy of the parameters is taken
(jax.device_get); nothing extra stays in VRAM. Every `save_every` steps, at
each stage change and at the end, the pending bests are written with orbax
into ONE folder, one subfolder per mode:

    <sim>_best.orbax/
        best/          {parameters, sampler_state, metrics}
        best_energy/   {parameters, sampler_state, metrics}
        best_vscore/   ...

With several Hydra stages each mode keeps the best of every stage:

    <sim>_best.orbax/<mode>/stage<k>/{parameters, sampler_state, metrics}

`metrics/metadata` (JSON) holds energy, variance, vscore, score, step, stage. Each
(mode, stage) folder is overwritten in place by an orbax AsyncCheckpointer
(write to a temporary folder, then rename: a dead job leaves the previous
best intact). The selection is done here, not by orbax' best_fn, because
the criteria change along the run (vscore bound, noise margin).

Trace: with orbax_path, every step (step, stage, local_step, energy,
variance, vscore) is appended to <sim>_trace.txt at each write, so long
runs can be followed live and nothing is lost if the job dies.

Recovery at a stage change
--------------------------
`stage_end_params(vstate)` is called by VMC_simulation.train before every
Hydra stage change. Normally the next stage starts from the FINAL state of
the current one (continuity). Only when that final state is clearly unstable
it returns the best state of the stage (primary mode) instead:

    - non-finite energies in the last `window` steps or non-finite
      parameters, or
    - BOTH: mean joint score S = E + N Var / (c |E|) (the "best" criterion)
      of the last `window` steps above the best running mean of S in the
      stage by more than rel_gap * |E|, AND median variance of the last
      window more than var_ratio times the one at that best window.

A slow drift or the usual noise at the end of a stage does not trigger it
(both energy and variance must have jumped). config0 keeper_setup:

    "recover": {"enabled": true, "window": 50, "rel_gap": 5e-3, "var_ratio": 3}
    ("recover": false disables it)

After training, `restore(vstate, mode)` loads the best parameters of the
last stage into vstate and sets best_state / best_step / best_state_energy /
best_state_vscore (the API used by observables.measureNdump).
"""

import json
import os
import shutil

import flax.serialization
import jax
import numpy as np
import numpy.typing as npt
import orbax.checkpoint as ocp

MODES = ("best_energy", "best_vscore", "best", "always", "pareto")
RECOVER = {"enabled": True, "window": 50, "rel_gap": 5e-3, "var_ratio": 3.0}


def _energy_bound(H):
    """sum_k ||h_k|| >= |E| for H = sum_k h_k (np.inf if H is not a LocalOperator)."""
    try:
        ops = (
            H.to_local_operator() if hasattr(H, "to_local_operator") else H
        ).operators
    except AttributeError:
        return np.inf

    def dense(o):
        return o.todense() if hasattr(o, "todense") else np.asarray(o)

    return float(sum(np.linalg.norm(dense(o), 2) for o in ops))


class _Tracker:
    """Best state of one criterion inside the current stage."""

    def __init__(self, mode, setup):
        if mode not in MODES:
            raise ValueError(f"keeper mode {mode!r}, expected some of {MODES}")
        self.mode = mode
        self.vscore_max = setup["vscore_max"]
        self.variance_rel_max = setup.get("variance_rel_max")
        self.c = setup["c"]
        self.z = setup["z"]
        self.window = setup.get("vscore_window", 0.01)
        self.best = None  # dict: energy, variance, vscore, score, step, stage, ...
        self.pending = None  # host copy waiting to be written
        self.saved_step = None
        self.manager = None
        self.unpublished = None  # (new, final) folders: written, not yet swapped in
        self.history = []  # bests of finished stages

    def score(self, rec):
        return rec["energy"] + abs(rec["energy"]) * rec["vscore"] / self.c

    def passes(self, rec):
        """rec within the vscore_max / variance_rel_max bounds (True when both are off)."""
        return (self.vscore_max is None or rec["vscore"] < self.vscore_max) and (
            self.variance_rel_max is None or rec["var_ok"]
        )

    def is_better(self, rec, e_low=np.inf):
        b = self.best
        if b is None or self.mode == "always":
            return True
        if self.mode == "best_vscore":
            ok_new, ok_old = self.passes(rec), self.passes(b)
            if ok_new != ok_old:
                return ok_new

            def near(r):
                return r["energy"] <= e_low + self.window * abs(e_low)

            if not near(b):  # the kept state fell behind the energy front
                return near(rec)
            return near(rec) and rec["vscore"] < b["vscore"]
        if self.mode == "best_energy":
            if self.vscore_max is not None or self.variance_rel_max is not None:
                ok_new, ok_old = self.passes(rec), self.passes(b)
                if ok_new != ok_old:
                    return ok_new
            return rec["energy"] < b["energy"]
        # best: joint score with optional noise margin
        margin = 0.0
        if self.z:
            margin = self.z * np.sqrt(
                (rec["variance"] + b["variance"]) / rec["n_samples"]
            )
        return self.score(rec) < self.score(b) - margin


def check_modes(mode):
    """
    The keeper modes of `mode` (a name or a list), without repetitions; raises
    ValueError if there is none, one is unknown or "pareto" comes first (the
    first mode is the primary one, and "pareto" keeps a set of states).
    """
    modes = list(dict.fromkeys([mode] if isinstance(mode, str) else list(mode)))
    if not modes:
        raise ValueError("keeper: at least one mode is needed")
    unknown = [m for m in modes if m not in MODES]
    if unknown:
        raise ValueError(f"keeper mode {unknown[0]!r}, expected some of {MODES}")
    if modes[0] == "pareto":
        raise ValueError(
            "keeper: 'pareto' keeps a set of states and cannot be the primary "
            "mode (the first of the list); put another mode first"
        )
    return modes


def dominates(a, b):
    """a dominates b in (energy, vscore): no worse in both and better in one."""
    return (
        a["energy"] <= b["energy"]
        and a["vscore"] <= b["vscore"]
        and (a["energy"] < b["energy"] or a["vscore"] < b["vscore"])
    )


class _ParetoFront:
    """
    States of the current stage that no other dominates in (energy, vscore),
    at most `size`, sorted by energy (hence by decreasing vscore).
    """

    mode = "pareto"

    def __init__(self, size, c):
        if int(size) < 2:
            raise ValueError(
                f"keeper pareto_size = {size}: at least 2 (the two ends of the front)"
            )
        self.size = int(size)
        self.c = c  # of the joint score, reported with each member
        self.members = []
        self.pending = {}  # step -> host copy (parameters, sampler_state)
        self.on_disk = set()  # steps written in the folder of the stage
        self.history = []  # members of the finished stages

    def offer(self, rec, host_copy):
        """Add rec unless a member dominates or equals it; True if it joined."""
        if any(
            dominates(m, rec)
            or (m["energy"], m["vscore"]) == (rec["energy"], rec["vscore"])
            for m in self.members
        ):
            return False
        kept = [m for m in self.members if not dominates(rec, m)]
        self.members = sorted([*kept, rec], key=lambda m: m["energy"])
        while len(self.members) > self.size:
            del self.members[self._most_crowded()]
        steps = {m["step"] for m in self.members}
        self.pending = {s: d for s, d in self.pending.items() if s in steps}
        if rec["step"] not in steps:
            return False
        self.pending[rec["step"]] = host_copy()
        return True

    def _most_crowded(self):
        """Index of the interior member with the smallest crowding distance."""
        energy = np.array([m["energy"] for m in self.members])
        vscore = np.array([m["vscore"] for m in self.members])
        log_v = np.log(np.maximum(vscore, np.finfo(float).tiny))
        span_e = (energy[-1] - energy[0]) or 1.0
        span_v = (log_v[0] - log_v[-1]) or 1.0
        crowding = (energy[2:] - energy[:-2]) / span_e + (
            log_v[:-2] - log_v[2:]
        ) / span_v
        return 1 + int(np.argmin(crowding))

    def metrics(self, rec):
        out = {
            k: rec[k]
            for k in ("energy", "variance", "vscore", "step", "local_step", "stage")
        }
        out["mode"] = self.mode
        out["score"] = rec["energy"] + abs(rec["energy"]) * rec["vscore"] / self.c
        return out

    def reset(self):
        """New stage: an empty front."""
        self.members, self.pending, self.on_disk = [], {}, set()


class BestIterKeeper:
    """
    Args:
        epochs: total epochs of the run.
        Hamiltonian, N: operator and number of sites (N enters the V-score).
        baseline: stop when the vscore falls under it.
        filename: legacy, flax bytes of the primary best state (None: off).
        mode: one mode or a list of them (the first is the primary one,
            used for the results). See MODES.
        orbax_path: folder of the on-disk bests (None: host RAM only).
        save_every: steps between writes of pending bests.
        start_fraction: within each stage, states are eligible after this
            fraction of the stage epochs (the first state is always taken).
        vscore_max: bound of best_energy (None: no bound).
        variance_rel_max: k, best_energy also needs variance <= k * median
            variance of the previous `variance_window` steps of the stage
            (None: off; on with fewer than 5 previous steps: no check).
        best_setup: {"c": 8.0, "z": 0.0} of the joint score.
        pareto_size: most members of the "pareto" front (at least 2).
        stage_epochs: epochs of each stage (default: one stage).
    """

    def __init__(
        self,
        epochs: int,
        Hamiltonian: npt.ArrayLike,
        N: int,
        baseline: float = 1e-8,
        filename=None,
        mode="best_energy",
        orbax_path: str | None = None,
        save_every: int = 50,
        start_fraction: float = 0.1,
        vscore_max: float | None = 0.05,
        variance_rel_max: float | None = None,
        variance_window: int = 50,
        best_setup: dict | None = None,
        stage_epochs: list | None = None,
        recover: dict | bool | None = None,
        pareto_size: int = 8,
    ):
        self.Hamiltonian = Hamiltonian
        self.N = N
        self.baseline = baseline
        self.filename = filename
        self.save_every = max(1, int(save_every))
        self.start_fraction = start_fraction
        self.stage_epochs = list(stage_epochs) if stage_epochs else [epochs]
        self.orbax_path = (
            os.path.abspath(orbax_path.rstrip("/")) if orbax_path else None
        )
        if self.orbax_path and os.path.isdir(self.orbax_path):
            shutil.rmtree(self.orbax_path)  # stale bests of a previous run
        self.trace_path = None
        self._trace = []
        if self.orbax_path:
            base = (
                self.orbax_path[: -len("_best.orbax")]
                if self.orbax_path.endswith("_best.orbax")
                else self.orbax_path
            )
            self.trace_path = base + "_trace.txt"
            os.makedirs(os.path.dirname(self.trace_path) or ".", exist_ok=True)
            with open(self.trace_path, "w") as f:
                f.write("# step stage local_step energy variance vscore\n")

        self.variance_window = max(1, int(variance_window))
        setup = {
            "vscore_max": vscore_max,
            "variance_rel_max": variance_rel_max,
            "c": 8.0,
            "z": 0.0,
            "vscore_window": 0.01,
            **(best_setup or {}),
        }
        self.E_bound = _energy_bound(Hamiltonian)
        self.e_low = (
            np.inf
        )  # lowest valid energy of the current stage within the bounds
        self.modes = check_modes(mode)
        self.primary = self.modes[0]
        self.trackers = {m: _Tracker(m, setup) for m in self.modes if m != "pareto"}
        self.pareto = (
            _ParetoFront(pareto_size, setup["c"]) if "pareto" in self.modes else None
        )

        self.step = -1
        self.stage = 0
        self.stage_start = 0
        self._host_cache = (None, None)  # (step, (params, sampler_state))

        # Filled by restore() (API of measureNdump)
        self.best_state = None
        self.best_state_energy = np.inf
        self.best_state_vscore = np.inf
        self.best_step = 0

        self.exit_msg = "Simulation finished with success"

        if isinstance(recover, bool):
            recover = {"enabled": recover}
        self.recover = {**RECOVER, **(recover or {})}
        self._stage_E, self._stage_V = [], []  # energies/variances of the current stage

    # ------------------------------------------------------------------
    # Callback
    # ------------------------------------------------------------------

    @property
    def threshold(self):
        n = self.stage_epochs[min(self.stage, len(self.stage_epochs) - 1)]
        return int(self.start_fraction * n)

    def update(self, step, log_data, driver):
        """NetKet callback: (step, log_data, driver) -> keep running."""
        self.step += 1
        stats = log_data[driver._loss_name]
        energy = float(np.real(stats.mean))
        variance = float(np.real(stats.variance))
        vscore = self.N * variance / energy**2
        rec = {
            "energy": energy,
            "variance": variance,
            "vscore": vscore,
            "step": self.step,
            "local_step": self.step - self.stage_start,
            "stage": self.stage,
            "n_samples": int(driver.state.n_samples),
            "var_ok": self._variance_ok(variance),
        }

        self._stage_E.append(energy)
        self._stage_V.append(variance)

        if self.trace_path:
            self._trace.append(
                f"{self.step} {self.stage} {rec['local_step']} {energy:.10g} {variance:.10g} {vscore:.10g}\n"
            )

        valid = bool(
            np.isfinite(energy)
            and np.isfinite(variance)
            and variance >= 0
            and abs(energy) <= self.E_bound
        )
        if valid and self.trackers[self.primary].passes(
            rec
        ):  # a variance spike never moves the front
            self.e_low = min(self.e_low, energy)
        eligible = rec["local_step"] > self.threshold
        for tr in self.trackers.values():
            if (
                valid
                and (eligible or tr.best is None)
                and tr.is_better(rec, self.e_low)
            ):
                tr.best = rec
                tr.pending = self._host_copy(driver.state)
                if tr.mode == self.primary and self.filename is not None:
                    with open(self.filename, "wb") as file:
                        file.write(flax.serialization.to_bytes(driver.state))
        if (
            self.pareto is not None
            and valid
            and rec["var_ok"]
            and (eligible or not self.pareto.members)
        ):
            self.pareto.offer(rec, lambda: self._host_copy(driver.state))

        if self.orbax_path and self.step % self.save_every == 0:
            self.flush(wait=False)

        survive = self.survive_condition(energy, vscore)
        if not survive:
            self.flush(wait=True)
        return survive

    # Old name of the callback method
    __call__ = update

    def _variance_ok(self, variance):
        """variance <= k * median of the previous window of the stage (True when off or too early)."""
        k = self.trackers[self.primary].variance_rel_max
        prev = np.asarray(self._stage_V[-self.variance_window :], float)
        prev = prev[np.isfinite(prev)]
        if k is None or len(prev) < 5:
            return True
        return bool(variance <= k * np.median(prev))

    def _host_copy(self, vstate):
        """Parameters + sampler state on host, shared by the modes of a step."""
        step, data = self._host_cache
        if step != self.step:
            data = (
                jax.device_get(vstate.parameters),
                jax.device_get(vstate.sampler_state),
            )
            self._host_cache = (self.step, data)
        return data

    # ------------------------------------------------------------------
    # Stages and disk
    # ------------------------------------------------------------------

    def _folder(self, mode, stage):
        """<orbax_path>/<mode>[/stage<k>] (stage level only with several stages)."""
        parts = [self.orbax_path, mode]
        if len(self.stage_epochs) > 1:
            parts.append(f"stage{stage}")
        return os.path.join(*parts)

    def _manager(self, tr):
        if tr.manager is None:
            tr.manager = ocp.AsyncCheckpointer(ocp.CompositeCheckpointHandler())
        return tr.manager

    def _metrics(self, tr):
        b = tr.best
        out = {
            k: b[k]
            for k in ("energy", "variance", "vscore", "step", "local_step", "stage")
        }
        out["mode"] = tr.mode
        out["score"] = tr.score(b)
        return out

    def flush(self, wait=True):
        """Write the pending bests (and the trace) to disk."""
        if not self.orbax_path:
            return
        if self._trace:
            with open(self.trace_path, "a") as f:
                f.writelines(self._trace)
            self._trace = []
        for tr in self.trackers.values():
            if tr.pending is None or tr.best["step"] == tr.saved_step:
                continue
            params, sampler_state = tr.pending
            manager = self._manager(tr)
            self._wait(tr)  # one write at a time per mode
            final = self._folder(tr.mode, tr.best["stage"])
            # write next to the old best and swap once complete: force=True on
            # the final folder would delete the old best before the new is written
            manager.save(
                final + ".new",
                args=ocp.args.Composite(
                    parameters=ocp.args.StandardSave(params),
                    sampler_state=ocp.args.StandardSave(sampler_state),
                    metrics=ocp.args.JsonSave(self._metrics(tr)),
                ),
                force=True,
            )
            tr.unpublished = (final + ".new", final)
            tr.saved_step = tr.best["step"]
            tr.pending = None  # free host RAM: it is on disk now
        self._write_front()
        if wait:
            for tr in self.trackers.values():
                self._wait(tr)

    def _write_front(self):
        """
        Write the new members of the Pareto front (synchronously), then its
        index front.json, then remove the folders of the members that left.
        """
        front = self.pareto
        if front is None:
            return
        steps = {m["step"] for m in front.members}
        if not front.pending and front.on_disk == steps:
            return
        folder = self._folder("pareto", self.stage)
        os.makedirs(folder, exist_ok=True)
        by_step = {m["step"]: m for m in front.members}
        checkpointer = ocp.Checkpointer(ocp.CompositeCheckpointHandler())
        for step, (params, sampler_state) in sorted(front.pending.items()):
            final = os.path.join(folder, str(step))
            checkpointer.save(
                final + ".new",
                args=ocp.args.Composite(
                    parameters=ocp.args.StandardSave(params),
                    sampler_state=ocp.args.StandardSave(sampler_state),
                    metrics=ocp.args.JsonSave(front.metrics(by_step[step])),
                ),
                force=True,
            )
            shutil.rmtree(final, ignore_errors=True)
            os.rename(final + ".new", final)
            front.on_disk.add(step)
        checkpointer.close()
        front.pending = {}
        index = [
            {**front.metrics(m), "path": os.path.join(folder, str(m["step"]))}
            for m in front.members
        ]
        tmp = os.path.join(folder, "front.json.tmp")
        with open(tmp, "w") as f:
            json.dump(index, f, indent=2)
        os.replace(tmp, os.path.join(folder, "front.json"))
        for step in front.on_disk - steps:
            shutil.rmtree(os.path.join(folder, str(step)), ignore_errors=True)
        front.on_disk &= steps

    @staticmethod
    def _wait(tr):
        """Finish the write of tr and swap the new best in place of the old one."""
        if tr.manager is not None:
            tr.manager.wait_until_finished()
        if tr.unpublished is None:
            return
        new, final = tr.unpublished
        old = final + ".old"
        if os.path.isdir(final):
            shutil.rmtree(old, ignore_errors=True)
            os.rename(final, old)
        os.rename(new, final)
        shutil.rmtree(old, ignore_errors=True)
        tr.unpublished = None

    def _close_stage(self):
        self.flush(wait=True)
        for tr in self.trackers.values():
            if tr.best is not None:
                entry = self._metrics(tr)
                entry["path"] = self.best_path(tr.mode, tr.best["stage"])
                if self.orbax_path is None:
                    entry["_params"] = tr.pending[0] if tr.pending else None
                tr.history.append(entry)
            if tr.manager is not None:
                tr.manager.close()
            tr.manager = None
        if self.pareto is not None:
            folder = self._folder("pareto", self.stage) if self.orbax_path else None
            self.pareto.history.extend(
                {
                    **self.pareto.metrics(m),
                    "path": os.path.join(folder, str(m["step"])) if folder else None,
                }
                for m in self.pareto.members
            )

    def new_stage(self, stage=None):
        """Call at a Hydra stage change (new architecture/irrep)."""
        self._close_stage()
        self.stage = self.stage + 1 if stage is None else stage
        self.stage_start = self.step + 1
        self.exit_msg = "Simulation finished with success"  # per stage
        for tr in self.trackers.values():
            tr.best, tr.pending, tr.saved_step = None, None, None
        if self.pareto is not None:
            self.pareto.reset()
        self._stage_E, self._stage_V = [], []
        self.e_low = np.inf

    def stage_end_check(self):
        """
        (unstable, message) for the end of the current stage, from the
        energies and variances of the stage (see "Recovery" above).
        """
        rc = self.recover
        E, V = np.asarray(self._stage_E, float), np.asarray(self._stage_V, float)
        w = int(min(rc["window"], max(5, len(E) // 10)))
        if len(E) < 2 * w:
            return False, "stage too short to judge"
        if not np.all(np.isfinite(E[-w:])):
            return True, "non-finite energies at the end of the stage"
        # joint score of the keeper (E + N Var / (c |E|)): a diverging state
        # (huge |E| with a huge variance) never looks like the best window
        c = self.trackers[self.primary].c
        with np.errstate(all="ignore"):
            S = E + self.N * V / (c * np.abs(E))
        run = np.convolve(S, np.ones(w) / w, mode="valid")  # NaN windows stay NaN
        if not np.any(np.isfinite(run)):
            return True, "no finite window in the stage"
        i = int(np.nanargmin(run))
        s_best, s_last = run[i], float(np.mean(S[-w:]))
        e_best, e_last = float(np.mean(E[i : i + w])), float(np.mean(E[-w:]))
        v_best, v_last = float(np.median(V[i : i + w])), float(np.median(V[-w:]))
        gap = (s_last - s_best) / abs(e_best)
        msg = (
            f"last {w} steps: E={e_last:.5g} Var={v_last:.3g}; best window "
            f"(local step {i}): E={e_best:.5g} Var={v_best:.3g}; score gap {gap:.2e}"
        )
        unstable = bool(gap > rc["rel_gap"] and v_last > rc["var_ratio"] * v_best)
        return unstable, msg

    def stage_end_params(self, vstate):
        """
        Parameters the next stage should start from: the final ones, or
        the best of the stage (primary mode) if the end is unstable.
        """
        params = vstate.parameters
        if not self.recover.get("enabled", True):
            return params
        finite = all(
            bool(np.all(np.isfinite(np.asarray(x))))
            for x in jax.tree_util.tree_leaves(jax.device_get(params))
        )
        unstable, msg = self.stage_end_check()
        if finite and not unstable:
            print(
                f"[keeper] stage{self.stage} ends stable ({msg}): next stage starts from the final state"
            )
            return params
        tr = self.trackers[self.primary]
        if tr.best is None:
            print(
                f"[keeper] stage{self.stage} ends unstable but no best was kept: final state used"
            )
            return params
        why = msg if finite else "non-finite parameters"
        if tr.pending is not None:
            best = tr.pending[0]
        else:
            self.flush(wait=True)
            best = ocp.PyTreeCheckpointer().restore(
                os.path.join(
                    self.best_path(self.primary, tr.best["stage"]), "parameters"
                )
            )
        print(
            f"[keeper] stage{self.stage} ends UNSTABLE ({why}): next stage starts from the "
            f"'{self.primary}' state of step {tr.best['step']} (E={tr.best['energy']:.6g})"
        )
        return flax.serialization.from_state_dict(params, best)

    def finalize(self):
        """End of training: write everything, keep the bests of the last stage."""
        last = {m: tr.best for m, tr in self.trackers.items()}
        pending = {m: tr.pending for m, tr in self.trackers.items()}
        self._close_stage()
        for m, tr in self.trackers.items():  # restore() reads the last stage
            tr.best = last[m]
            tr.pending = pending[m] if self.orbax_path is None else None

    def best_path(self, mode, stage):
        """Folder of the best of (mode, stage) on disk, or None."""
        if not self.orbax_path:
            return None
        path = self._folder(mode, stage)
        return path if os.path.isdir(os.path.join(path, "parameters")) else None

    def summary(self):
        """
        {mode: [best of each stage]} for the results JSON; "pareto" lists the
        members of the front of every stage (each one says its stage).
        """
        out = {
            m: [
                {k: v for k, v in e.items() if not k.startswith("_")}
                for e in tr.history
            ]
            for m, tr in self.trackers.items()
        }
        if self.pareto is not None:
            out["pareto"] = [dict(e) for e in self.pareto.history]
        return out

    def restore(self, vstate, mode=None):
        """
        Load into vstate the best parameters of `mode` (default: primary)
        in the last stage and expose them as best_state/best_* .
        """
        mode = mode or self.primary
        if mode == "pareto":
            raise ValueError(
                "keeper: 'pareto' keeps several states; load one of "
                "<sim>_best.orbax/pareto/<step> with load_from"
            )
        tr = self.trackers[mode]
        if tr.best is None:  # the last stage never produced a valid state
            print(
                f"[keeper] no valid state kept for mode {mode!r}: the final state is used"
            )
            self.best_state, self.best_step = vstate, self.step
            self.best_state_energy = self.best_state_vscore = np.nan
            return vstate
        if self.orbax_path:
            path = self.best_path(mode, tr.best["stage"])
            params = ocp.PyTreeCheckpointer().restore(os.path.join(path, "parameters"))
        else:
            params = tr.pending[0]
        # same container types as the live parameters (dict/FrozenDict)
        vstate.parameters = flax.serialization.from_state_dict(
            vstate.parameters, params
        )
        self.best_state = vstate
        self.best_state_energy = tr.best["energy"]
        self.best_state_vscore = tr.best["vscore"]
        self.best_step = tr.best["step"]
        return vstate

    # ------------------------------------------------------------------

    def survive_condition(self, energy, vscore):

        survive = True
        if vscore < self.baseline:
            survive = False
            self.exit_msg = f"Vscore {vscore:.3e} is below baseline {self.baseline}"
            print(self.exit_msg)
        if not np.isfinite(energy):
            survive = False
            self.exit_msg = f"Energy has diverged ({energy:.3e}). Simulation crashed."
            print(self.exit_msg)

        return survive
