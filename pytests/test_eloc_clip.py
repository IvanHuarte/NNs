"""Clipped local energies in the SR forces (VMC_SR_netket eloc_clip): logged energy unclipped, forces clipped."""
import os
import sys

import jax
import jax.numpy as jnp
import netket as nk
import numpy as np
import optax

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from Hydra.VMC.drivers.netket.vmc_sr import VMC_SR_netket, anneal_temperature, clip_local_energies  # noqa: E402


def test_clip_local_energies():
    e = jnp.asarray([1.0, 1.1, 0.9, 1.0, 50.0, -40.0]) + 1j * jnp.asarray([0.0, 0.1, -0.1, 0.0, 9.0, 0.0])
    c = clip_local_energies(e, 2.0)
    med = np.median(np.asarray(e.real))
    d = np.mean(np.abs(np.asarray(e.real) - med))
    assert np.all(np.abs(np.asarray(c.real) - med) <= 2.0 * d + 1e-12)
    assert np.allclose(c.real[:4], e.real[:4])  # the bulk is untouched
    assert c.real[4] < 50.0 and c.real[5] > -40.0 and c.imag[4] < 9.0


def _driver(clip, anneal=None):
    hi = nk.hilbert.Spin(0.5, 6)
    g = nk.graph.Chain(6)
    H = nk.operator.Ising(hi, g, h=1.0)
    vs = nk.vqs.MCState(nk.sampler.MetropolisLocal(hi), nk.models.RBM(alpha=1, param_dtype=complex),
                        n_samples=256, seed=1, sampler_seed=2)
    setup = {"linear_solver": "cholesky_with_fallback", "eloc_clip": clip, "anneal": anneal}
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
    diff = jax.tree_util.tree_reduce(lambda a, b: a + b,
                                     jax.tree_util.tree_map(lambda a, b: float(jnp.abs(a - b).sum()), dp0, dp1))
    assert diff > 1e-8  # forces: clipped
    assert "local_estimators" not in vs1.__dict__  # the method is restored


def test_anneal_schedule():
    a = {"T0": 0.5, "steps": 100}
    assert anneal_temperature(None, 3) == 0.0
    assert np.isclose(anneal_temperature(a, 0), 0.5) and np.isclose(anneal_temperature(a, 50), 0.25)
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
    diff = jax.tree_util.tree_reduce(lambda a, b: a + b,
                                     jax.tree_util.tree_map(lambda a, b: float(jnp.abs(a - b).sum()), dp0, dp1))
    assert diff > 1e-8
    assert "local_estimators" not in vs1.__dict__
