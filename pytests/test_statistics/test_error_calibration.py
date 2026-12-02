"""
Calibration of the Monte Carlo error bars (decision 0028): replicas of a small
system whose exact <H> for the sampled psi is known by a full sum.

Each replica is a group of 32 independent Metropolis chains and its error bar
comes from NetKet's statistics, the estimator of the runs and of the
re-evaluations (from 32 chains on it uses the spread of the chain means, so it
includes the autocorrelation). The chains are short and few proposals
separate two samples, so the samples are strongly autocorrelated and a naive
error sqrt(Var / n) is far too small. A calibrated error leaves about 68 % of
the replicas within 1 sigma of the exact value and about 95 % within 2 sigma;
the exact fractions follow from the Student t distribution with 31 degrees
of freedom.

Run (CPU is enough, ~10 s):
    JAX_PLATFORMS=cpu .venv/bin/python -m pytest pytests/test_statistics -q
"""

import flax.linen as nn
import jax.numpy as jnp
import netket as nk
import numpy as np
from scipy import stats as scipy_stats

L = 4
N_REPLICAS = 96
CHAINS_PER_REPLICA = 32  # from 32 chains on, NetKet uses the chain means
SAMPLES_PER_CHAIN = 128
SWEEP_SIZE = 4  # exchange proposals between two samples (N = 16 spins)
DISCARD_PER_CHAIN = 2048  # samples; the chains start from random states
Z_TOLERANCE = 4.0  # binomial standard deviations allowed for each fraction


def expected_fraction(k):
    """Fraction of replicas within k error bars (NetKet divides the variance
    of the chain means by n, not by n - 1)."""
    n = CHAINS_PER_REPLICA
    t = scipy_stats.t(df=n - 1)
    return 2 * t.cdf(k * np.sqrt((n - 1) / n)) - 1


def tolerance(p):
    return Z_TOLERANCE * np.sqrt(p * (1 - p) / N_REPLICAS)


def replicas():
    """Exact <H>; means, NetKet error bars and naive errors of the replicas."""
    graph = nk.graph.Square(L, pbc=True)
    hilbert = nk.hilbert.Spin(s=1 / 2, N=graph.n_nodes, total_sz=0)
    hamiltonian = nk.operator.Heisenberg(hilbert, graph)
    model = nk.models.RBM(
        alpha=1,
        param_dtype=float,
        kernel_init=nn.initializers.normal(0.3),
        hidden_bias_init=nn.initializers.normal(0.3),
    )

    n_chains = N_REPLICAS * CHAINS_PER_REPLICA
    sampler = nk.sampler.MetropolisExchange(
        hilbert, graph=graph, n_chains=n_chains, sweep_size=SWEEP_SIZE
    )
    vstate = nk.vqs.MCState(
        sampler,
        model,
        n_samples=n_chains * SAMPLES_PER_CHAIN,
        n_discard_per_chain=DISCARD_PER_CHAIN,
        seed=1,
        sampler_seed=2,
        chunk_size=8192,
    )
    exact_state = nk.vqs.FullSumState(hilbert, model, variables=vstate.variables)
    exact = float(np.real(exact_state.expect(hamiltonian).mean))

    e_loc = np.asarray(vstate.local_estimators(hamiltonian).data)
    assert e_loc.shape == (n_chains, SAMPLES_PER_CHAIN)
    e_loc = np.real(e_loc).reshape(N_REPLICAS, CHAINS_PER_REPLICA, SAMPLES_PER_CHAIN)

    means, errors, naive = [], [], []
    for chains in e_loc:
        stats = nk.stats.statistics(jnp.asarray(chains))
        means.append(float(np.real(stats.mean)))
        errors.append(float(stats.error_of_mean))
        naive.append(float(np.sqrt(np.var(chains) / chains.size)))
    return exact, np.array(means), np.array(errors), np.array(naive)


def test_error_bars_are_calibrated():
    exact, means, errors, naive = replicas()
    deviation = np.abs(means - exact)
    for k in (1, 2):
        p = expected_fraction(k)
        within = np.mean(deviation < k * errors)
        assert abs(within - p) < tolerance(p), (
            f"{within:.2f} of the replicas within {k} sigma, expected {p:.2f}"
        )

    # The samples are autocorrelated: an error that lost the autocorrelation
    # (the naive one) leaves far fewer replicas within 1 sigma, so this test
    # would catch it.
    p1 = expected_fraction(1)
    naive_within = np.mean(deviation < naive)
    assert naive_within < p1 - tolerance(p1), (
        f"naive error: {naive_within:.2f} within 1 sigma; the test has no power"
    )
