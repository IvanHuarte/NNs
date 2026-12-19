"""
Resuming with load_model "sampler": true on more than one device: the sampler
state saved by the Checkpoint callback is placed on this run's devices.

Each case runs in a subprocess with 2 simulated CPU devices (the device count
is fixed when JAX starts).

Run (CPU is enough):
    JAX_PLATFORMS=cpu .venv/bin/python -m pytest pytests/test_hydra/test_load_sampler_state.py -q
"""

import os
import subprocess
import sys
import textwrap

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))

SCRIPT = textwrap.dedent(
    """
    import sys
    from types import SimpleNamespace

    import jax
    import netket as nk
    import numpy as np
    import orbax.checkpoint as ocp

    sys.path.insert(0, {root!r})
    from Hydra.NN.Hydra import Hydra

    assert jax.device_count() == 2
    HI = nk.hilbert.Spin(s=1 / 2, N=6)
    CHECKPOINT = {tmp!r} + "/run_checkpoint.orbax"
    STEP = 7

    def make_vstate(seed):
        # MultipleRules, as Hydra's SamplerFactory builds it: its rule_state is a
        # tuple of None, which the checkpoint restores as a list
        rule = nk.sampler.rules.MultipleRules([nk.sampler.rules.LocalRule()], [1.0])
        sampler = nk.sampler.MetropolisSampler(HI, rule, n_chains_per_rank=4)
        return nk.vqs.MCState(
            sampler, nk.models.RBM(alpha=1), n_samples=32, seed=seed, sampler_seed=seed
        )

    source = make_vstate(0)
    source.sample()
    # what the Checkpoint callback writes: a host copy of the sampler state
    manager = ocp.CheckpointManager(CHECKPOINT, item_names=("sampler_state",))
    manager.save(
        STEP,
        args=ocp.args.Composite(
            sampler_state=ocp.args.StandardSave(jax.device_get(source.sampler_state))
        ),
    )
    manager.wait_until_finished()

    resumed = make_vstate(1)
    load_model = {{
        "parameters": False, "sampler": True, "checkpoint": STEP,
        "load_from": [CHECKPOINT + "/"],
    }}
    resumed = Hydra.load_vstate(SimpleNamespace(load_model=load_model), resumed)
    np.testing.assert_array_equal(
        np.asarray(resumed.sampler_state.σ), np.asarray(source.sampler_state.σ)
    )
    for leaf, ref in zip(
        jax.tree.leaves(resumed.sampler_state), jax.tree.leaves(make_vstate(2).sampler_state)
    ):
        assert leaf.sharding.is_equivalent_to(ref.sharding, leaf.ndim), (leaf, ref)
    resumed.sample()  # reset + sweeps on the 2 devices
    print("OK")
    """
)


def run_on_two_devices(tmp_path):
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        XLA_FLAGS="--xla_force_host_platform_device_count=2",
    )
    script = SCRIPT.format(root=ROOT, tmp=str(tmp_path))
    return subprocess.run(
        [sys.executable, "-c", script], env=env, capture_output=True, text=True
    )


def test_sampler_state_resumes_on_two_devices(tmp_path):
    result = run_on_two_devices(tmp_path)
    assert result.returncode == 0, result.stderr[-3000:]
    assert result.stdout.strip().endswith("OK")
