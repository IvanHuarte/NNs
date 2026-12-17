"""
config0 "chunk_sampler" reaches the Metropolis sampler: the network evaluations of
reset() and of every sampling step run in chunks of that many chains.

Run (CPU is enough):
    JAX_PLATFORMS=cpu .venv/bin/python -m pytest pytests/test_sampler -q
"""

import copy
import os
import sys

import flax.linen as nn
import netket as nk
import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
sys.path.append(ROOT)
from Hydra.sampler.sampler import SamplerFactory

N = 6
HI = nk.hilbert.Spin(s=1 / 2, N=N)
N_CHAINS = 8

SETUP = {
    "selection": "metropolis",
    "metropolis": {
        "sampler": {"rules": ["LocalRule"], "prules": [1.0], "initial_state": None},
        "n_chains_per_rank": N_CHAINS,
        "n_samples_per_chain": 4,
    },
    "nkARSampler": {},
    "n_chains_per_rank": N_CHAINS,
    "n_samples_per_chain": 4,
    "chunk_sampler": None,
    "chunk_vstate": 1024,
}


def sampler_with_chunk(chunk):
    setup = copy.deepcopy(SETUP)
    setup["chunk_sampler"] = chunk
    return SamplerFactory(setup).get_sampler(HI)


def test_netket_metropolis_constructor_drops_chunk_size():
    """Learning test: netket 3.22.3 accepts chunk_size and never stores it."""
    sampler = nk.sampler.MetropolisLocal(HI, n_chains=N_CHAINS, chunk_size=2)
    assert sampler.chunk_size is None


@pytest.mark.parametrize("chunk", [None, 2, N_CHAINS])
def test_chunk_sampler_reaches_the_sampler(chunk):
    assert sampler_with_chunk(chunk).chunk_size == chunk


def test_chunk_sampler_must_divide_the_chains_per_rank():
    with pytest.raises(ValueError, match="chunk_sampler"):
        sampler_with_chunk(3)


BATCHES = []


class BatchRecorder(nn.Module):
    """RBM that records the batch sizes it is traced with."""

    @nn.compact
    def __call__(self, x):
        BATCHES.append(x.shape[0])
        return nk.models.RBM(alpha=1)(x)


def test_reset_and_sampling_evaluate_the_network_in_chunks():
    sampler = sampler_with_chunk(2)
    vstate = nk.vqs.MCState(sampler, BatchRecorder(), n_samples=32, seed=0)
    BATCHES.clear()
    samples = vstate.sample()
    assert samples.shape[-1] == N
    assert max(BATCHES) == 2  # never all N_CHAINS chains at once
    assert np.all(np.isfinite(np.asarray(vstate.sampler_state.log_prob)))


def test_chunked_sampling_gives_the_same_chains():
    """Chunking only splits the evaluations: same seed, same samples."""

    def sample(chunk):
        vstate = nk.vqs.MCState(
            sampler_with_chunk(chunk),
            nk.models.RBM(alpha=1),
            n_samples=32,
            seed=0,
            sampler_seed=1,
        )
        return np.asarray(vstate.sample())

    np.testing.assert_array_equal(sample(None), sample(2))
