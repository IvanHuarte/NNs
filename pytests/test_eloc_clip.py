"""Clipped local energies in the SR forces (VMC_SR_netket eloc_clip): logged energy unclipped, forces clipped."""

import os
import sys

import jax
import jax.numpy as jnp
import netket as nk
import numpy as np
import optax

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from Hydra.VMC.drivers.netket.vmc_sr import (
    VMC_SR_netket,
    anneal_temperature,
    clip_local_energies,
)  # noqa: E402


def test_clip_local_energies():
    e = jnp.asarray([1.0, 1.1, 0.9, 1.0, 50.0, -40.0]) + 1j * jnp.asarray(
        [0.0, 0.1, -0.1, 0.0, 9.0, 0.0]
    )
    c = clip_local_energies(e, 2.0)
    med = np.median(np.asarray(e.real))
    d = np.mean(np.abs(np.asarray(e.real) - med))
    assert np.all(np.abs(np.asarray(c.real) - med) <= 2.0 * d + 1e-12)
    assert np.allclose(c.real[:4], e.real[:4])  # the bulk is untouched
    assert c.real[4] < 50.0 and c.real[5] > -40.0 and c.imag[4] < 9.0


def _driver(clip, anneal=None, trust=None, chunk_size_bwd=None):
    hi = nk.hilbert.Spin(0.5, 6)
    g = nk.graph.Chain(6)
    H = nk.operator.Ising(hi, g, h=1.0)
    vs = nk.vqs.MCState(
        nk.sampler.MetropolisLocal(hi),
        nk.models.RBM(alpha=1, param_dtype=complex),
        n_samples=256,
        seed=1,
        sampler_seed=2,
    )
    setup = {
        "linear_solver": "cholesky_with_fallback",
        "eloc_clip": clip,
        "anneal": anneal,
        "trust": trust,
        "chunk_size_bwd": chunk_size_bwd,
    }
    return VMC_SR_netket(H, optax.sgd(0.01), vs, setup, diag_shift=0.01), vs, H


def test_driver_logs_unclipped_energy_and_clips_forces():
    d0, vs0, H = _driver(None)
    d1, vs1, _ = _driver(0.5)  # aggressive clip: many local energies change
    vs1.parameters = vs0.parameters
    vs1.sampler_state = vs0.sampler_state
    vs0.reset(), vs1.reset()
    s0, dp0 = d0.compute_loss_and_update()
    s1, dp1 = d1.compute_loss_and_update()
    assert np.allclose(np.asarray(vs0.samples), np.asarray(vs1.samples))
    assert np.isclose(complex(s0.mean), complex(s1.mean))  # logged energy: unclipped
    diff = jax.tree_util.tree_reduce(
        lambda a, b: a + b,
        jax.tree_util.tree_map(lambda a, b: float(jnp.abs(a - b).sum()), dp0, dp1),
    )
    assert diff > 1e-8  # forces: clipped
    assert "local_estimators" not in vs1.__dict__  # the method is restored


def test_anneal_schedule():
    a = {"T0": 0.5, "steps": 100}
    assert anneal_temperature(None, 3) == 0.0
    assert np.isclose(anneal_temperature(a, 0), 0.5) and np.isclose(
        anneal_temperature(a, 50), 0.25
    )
    assert anneal_temperature(a, 100) == 0.0 and anneal_temperature(a, 500) == 0.0


def test_anneal_changes_forces_not_logged_energy():
    d0, vs0, H = _driver(None)
    d1, vs1, _ = _driver(None, anneal={"T0": 1.0, "steps": 10})
    vs1.parameters = vs0.parameters
    vs1.sampler_state = vs0.sampler_state
    vs0.reset(), vs1.reset()
    assert np.isclose(d1.temperature, 1.0)
    s0, dp0 = d0.compute_loss_and_update()
    s1, dp1 = d1.compute_loss_and_update()
    assert np.isclose(complex(s0.mean), complex(s1.mean))
    diff = jax.tree_util.tree_reduce(
        lambda a, b: a + b,
        jax.tree_util.tree_map(lambda a, b: float(jnp.abs(a - b).sum()), dp0, dp1),
    )
    assert diff > 1e-8
    assert "local_estimators" not in vs1.__dict__


def test_trust_region_scales_only_kicks():
    from Hydra.VMC.drivers.netket.vmc_sr import fisher_norm

    d, vs, H = _driver(None, trust={"c": 2.0, "window": 10, "warmup": 3})
    vs.reset()
    _, dp = d._loss_and_update()
    q = fisher_norm(
        vs._apply_fun, vs.parameters, vs.model_state, vs.samples.reshape(-1, 6), dp
    )
    assert q > 0
    # history of small steps, then the same step again: it is a "kick" relative to the history -> scaled to the cap
    d._q_hist[:] = [q / 100.0] * 5
    dp2 = d._trust_region(dp)
    assert np.isclose(d.trust_info["scale"], (2.0 * q / 100.0 / q) ** 0.5, rtol=1e-6)
    q2 = fisher_norm(
        vs._apply_fun, vs.parameters, vs.model_state, vs.samples.reshape(-1, 6), dp2
    )
    assert np.isclose(q2, 2.0 * q / 100.0, rtol=1e-4)
    # a step within c * median is left alone
    d._q_hist[:] = [q] * 5
    d._trust_region(dp)
    assert d.trust_info["scale"] == 1.0
    # full driver path runs (warmup not reached: unscaled)
    d2, vs2, _ = _driver(None, trust={"c": 4.0})
    vs2.reset()
    s, dp3 = d2.compute_loss_and_update()
    assert np.isfinite(complex(s.mean)) and d2.trust_info["scale"] == 1.0


def test_fisher_norm_compiles_once():
    from Hydra.VMC.drivers.netket.vmc_sr import _jvp_logpsi, fisher_norm

    d, vs, H = _driver(None)
    vs.reset()
    _, dp = d._loss_and_update()
    x = vs.samples.reshape(-1, 6)
    fisher_norm(vs._apply_fun, vs.parameters, vs.model_state, x, dp)
    n = _jvp_logpsi._cache_size()
    dp2 = jax.tree_util.tree_map(
        lambda a: 0.5 * a, dp
    )  # new values, same shapes: no recompilation
    fisher_norm(vs._apply_fun, vs.parameters, vs.model_state, x, dp2)
    assert _jvp_logpsi._cache_size() == n


def test_trust_region_evaluates_in_the_driver_chunks(monkeypatch):
    """The jvp of the trust region runs on chunk_size_bwd samples at a time (a symmetrized net evaluates each
    sample once per group element, so a fixed larger chunk ran out of GPU memory), with the same q."""
    from Hydra.VMC.drivers.netket import vmc_sr

    d, vs, _ = _driver(None, trust={"c": 4.0}, chunk_size_bwd=16)
    vs.reset()
    _, dp = d._loss_and_update()
    chunks = []
    fisher_norm = vmc_sr.fisher_norm

    def spy(*args, chunk):
        chunks.append(chunk)
        return fisher_norm(*args, chunk=chunk)

    monkeypatch.setattr(vmc_sr, "fisher_norm", spy)
    d._trust_region(dp)
    assert chunks == [16]
    x = vs.samples.reshape(-1, 6)
    q16 = fisher_norm(vs._apply_fun, vs.parameters, vs.model_state, x, dp, chunk=16)
    q256 = fisher_norm(vs._apply_fun, vs.parameters, vs.model_state, x, dp, chunk=256)
    assert np.isclose(q16, q256, rtol=1e-10)
