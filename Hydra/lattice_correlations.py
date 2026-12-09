"""
Spin and dimer correlations, structure factors and correlation ratios of a
variational state on an L x L torus, from Monte Carlo samples.

Conventions
- Sites are row-major: site i = x * L + y, offsets r = (dx, dy) taken mod L.
- Spins in S = sigma / 2 units; samples hold sigma = +-1.
- S_i . S_j = P_ij / 2 - 1/4 (i != j), with P_ij the swap of sites i and j.
  The local estimator of P_ij is 1 if sigma_i = sigma_j, else
  psi(P_ij sigma) / psi(sigma): one network evaluation per pair.
- Translation averages: C(r) = (1/N) sum_i <S_i . S_{i+r}>. The diagonal part
  uses every reference site; off-diagonal parts use one uniformly random
  reference site per sample (an unbiased estimate of the same average).
- Dimers are x bonds, D_i = S_i . S_{i+x}; D(r) is the connected correlation
  <D_0 D_r> - <D>^2.
- Structure factors S(q) = sum_r exp(i q.r) C(r) on the grid q = 2 pi (n, m) / L.
- Correlation ratio R = 1 - S(Q + dq) / S(Q), dq = (2 pi / L along x and y,
  averaged); R -> 1 with long-range order at Q, -> 0 without it.

Errors are naive standard errors of the sample mean (autocorrelation ignored).
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

NEEL_Q = (1, 1)  # (pi, pi) in units of pi
COLUMNAR_X_Q = (1, 0)  # (pi, 0): x-dimer order of a columnar or plaquette VBS


@dataclass(frozen=True)
class Correlations:
    mean: np.ndarray  # (L, L), indexed by the offset r = (dx, dy)
    error: np.ndarray  # (L, L)


def lattice_side(n_sites):
    L = int(round(np.sqrt(n_sites)))
    if L * L != n_sites:
        raise ValueError(f"{n_sites} sites is not an L x L lattice")
    return L


def flat_samples(vstate):
    N = vstate.hilbert.size
    return jnp.asarray(vstate.samples).reshape(-1, N)


def spin_correlations(vstate, key, *, chunk_size=1024):
    """C(r) = (1/N) sum_i <S_i . S_{i+r}> (S units); C(0) = 3/4."""
    sigma = flat_samples(vstate)
    L = lattice_side(sigma.shape[1])
    i0 = jax.random.randint(key, (sigma.shape[0],), 0, L * L)
    values = np.concatenate(
        [
            _spin_block(vstate, sigma[b], i0[b], L, chunk_size)
            for b in _sample_blocks(sigma.shape[0], L * L, chunk_size)
        ]
    )
    values[:, 0, 0] = 3 / 4
    return _mean_and_error(values)


def dimer_correlations(vstate, key, *, chunk_size=1024):
    """Connected x-dimer correlations D(r) and the mean bond value <D>."""
    sigma = flat_samples(vstate)
    L = lattice_side(sigma.shape[1])
    i0 = jax.random.randint(key, (sigma.shape[0],), 0, L * L)
    blocks = [
        _dimer_block(vstate, sigma[b], i0[b], L, chunk_size)
        for b in _sample_blocks(sigma.shape[0], L * L, chunk_size)
    ]
    p_a = np.concatenate([blk[0] for blk in blocks])  # (n_samples,)
    p_b = np.concatenate([blk[1] for blk in blocks])  # (n_samples, N)
    p_ab = np.concatenate([blk[2] for blk in blocks])  # (n_samples, N)
    # D = P / 2 - 1/4, so <D_a D_b> = <P_a P_b>/4 - (<P_a> + <P_b>)/8 + 1/16
    mean_bond = float(np.mean(p_a) / 2 - 1 / 4)
    dd = p_ab / 4 - (p_a[:, None] + p_b) / 8 + 1 / 16
    values = (dd - mean_bond**2).reshape(-1, L, L)
    return _mean_and_error(values), mean_bond


def _spin_block(vstate, sigma, i0, L, chunk_size):
    n_samples = sigma.shape[0]
    zz = _diagonal_zz(sigma.reshape(n_samples, L, L)) / 4  # all reference sites
    partners = _shifted_sites(i0, L)  # (n_samples, N): site i0 + r for each r
    configs = _swap(_repeat(sigma, L * L), i0[:, None], partners)
    # (S+_i S-_j + S-_i S+_j) / 2 connects antiparallel pairs with element 1/2
    xy = _swap_estimator(vstate, sigma, configs, chunk_size) / 2
    antiparallel = _take(sigma, i0[:, None]) != _take(sigma, partners)
    xy = jnp.where(antiparallel, xy, 0.0)
    return np.asarray(zz + xy.reshape(n_samples, L, L))


def _dimer_block(vstate, sigma, i0, L, chunk_size):
    """Swap estimators of P_a, P_b and (P_a P_b + P_b P_a)/2 for the reference
    bond a = (i0, i0 + x) and the bonds b_r = (i0 + r, i0 + r + x)."""
    N = L * L
    a = (i0[:, None], _site_plus(i0, L, 1, 0)[:, None])
    starts = _shifted_sites(i0, L)
    b = (starts, _site_plus(starts, L, 1, 0))
    base = _repeat(sigma, N)

    p_a = _swap_estimator(vstate, sigma, _swap(sigma[:, None], *a), chunk_size)
    p_b = _swap_estimator(vstate, sigma, _swap(base, *b), chunk_size)
    ab = _swap(_swap(base, *a), *b)  # P_a first, then P_b
    p_ab = _swap_estimator(vstate, sigma, ab, chunk_size)
    # the order matters only when the bonds share a site (r = +-x): there
    # the Hermitian part averages both orders
    shared = _overlapping_offsets(L)
    ba = _swap(_swap(base[:, shared], b[0][:, shared], b[1][:, shared]), *a)
    p_ba = _swap_estimator(vstate, sigma, ba, chunk_size)
    p_ab = p_ab.at[:, shared].set((p_ab[:, shared] + p_ba) / 2)
    return np.asarray(p_a[:, 0]), np.asarray(p_b), np.asarray(p_ab)


def structure_factor(correlations):
    """S(q) on the q grid, from C(r) (real for inversion-symmetric C)."""
    return np.real(np.fft.fft2(correlations))


def correlation_ratio(s_q, q_units_of_pi):
    """1 - S(Q + dq) / S(Q), averaged over dq along x and y."""
    L = s_q.shape[0]
    n, m = (int(round(c * L / 2)) % L for c in q_units_of_pi)
    shifted = (s_q[(n + 1) % L, m] + s_q[n, (m + 1) % L]) / 2
    return 1 - shifted / s_q[n, m]


def order_parameter_squared(s_q, q_units_of_pi):
    """m^2(L) = S(Q) / N."""
    L = s_q.shape[0]
    n, m = (int(round(c * L / 2)) % L for c in q_units_of_pi)
    return s_q[n, m] / L**2


# ---------------------------------------------------------------- helpers


def _sample_blocks(n_samples, n_configs_per_sample, chunk_size):
    """Slices of samples whose swapped configurations fit about 4 chunks."""
    size = max(1, 4 * chunk_size // n_configs_per_sample)
    return [slice(s, s + size) for s in range(0, n_samples, size)]


def _diagonal_zz(grid):
    """(n_samples, L, L): (1/N) sum_i sigma_i sigma_{i+r} by FFT."""
    f = jnp.fft.fft2(grid.astype(jnp.float64))
    return jnp.real(jnp.fft.ifft2(jnp.conj(f) * f)) / grid[0].size


def _site_plus(site, L, dx, dy):
    x, y = site // L, site % L
    return ((x + dx) % L) * L + (y + dy) % L


def _shifted_sites(i0, L):
    dx, dy = np.divmod(np.arange(L * L), L)
    return _site_plus(i0[:, None], L, dx[None], dy[None])


def _overlapping_offsets(L):
    """Offset indices r = +x and r = -x, where x bonds b_0 and b_r share a site."""
    return np.array(sorted({(1 % L) * L, (-1 % L) * L}))


def _repeat(sigma, n):
    return jnp.repeat(sigma[:, None], n, axis=1)


def _take(sigma, sites):
    return jnp.take_along_axis(sigma, sites, axis=1)


def _swap(configs, i, j):
    """configs (n_samples, M, N) with sites i and j (n_samples, M) swapped."""
    i, j = jnp.broadcast_arrays(i, j)
    rows = jnp.arange(configs.shape[0])[:, None]
    cols = jnp.arange(configs.shape[1])[None]
    s_i, s_j = configs[rows, cols, i], configs[rows, cols, j]
    return configs.at[rows, cols, i].set(s_j).at[rows, cols, j].set(s_i)


def _swap_estimator(vstate, sigma, configs, chunk_size):
    """Re psi(configs) / psi(sigma), exactly 1 where configs == sigma:
    (n_samples, M)."""
    n_samples, M, N = configs.shape
    log_ref = log_values(vstate, sigma, chunk_size)
    log_new = log_values(vstate, configs.reshape(-1, N), chunk_size)
    ratio = jnp.exp(log_new.reshape(n_samples, M) - log_ref[:, None]).real
    unchanged = jnp.all(configs == sigma[:, None], axis=-1)
    return jnp.where(unchanged, 1.0, ratio)


def log_values(vstate, configs, chunk_size):
    """log psi of configs (M, N), evaluated in blocks of chunk_size."""
    blocks = [
        vstate.log_value(configs[start : start + chunk_size])
        for start in range(0, configs.shape[0], chunk_size)
    ]
    return jnp.concatenate(blocks).astype(jnp.complex128)


def _mean_and_error(values):
    n = values.shape[0]
    return Correlations(values.mean(0), values.std(0, ddof=1) / np.sqrt(n))
