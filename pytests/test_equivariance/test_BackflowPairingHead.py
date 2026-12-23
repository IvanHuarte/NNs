"""
BackflowPairingHead (BPH): psi(s) = (-1)^{sum_a r_a} det Phi_{r_a r'_b}(s), with
Phi_ij = zeta_ij sum_c y^up_ic K_c(R_i - R_j) y^down_jc built from a backbone grid.

References: the fermionic Pfaffian Pf[Phi^{s_i s_j}_ij] (arXiv:2612.20042,
Eq. (3)) for the determinant and its sign, and a numpy transcription of the
module docstring for the whole head.

Run (CPU is enough):
    JAX_PLATFORMS=cpu .venv/bin/python -m pytest pytests/test_equivariance/test_BackflowPairingHead.py -q
"""

import copy
import os
import sys
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import netket as nk
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))
from Hydra.label_utils import HEAD_ABBR
from Hydra.NN import precision
from Hydra.NN.NeuralNetwork import NeuralNetwork
from Hydra.NN.NN.FluxModules.Sequential import Sequential
from Hydra.NN.NN.FluxModules.Sequivariant import Sequivariant
from Hydra.NN.NN.SingleModules.BackflowPairingHead import (
    PAIRING_SIGNS,
    BackflowPairingHead,
    log_projected_amplitude,
)
from Hydra.NN.NN.SingleModules.CvT3 import CvT3
from Hydra.NN.NN.SingleModules.mean_field import dsl_pairing_function
from Hydra.NN.NN.SingleModules.ViT2D import ViT2D
from Hydra.NN.utils import setup_from_template
from pytests.test_equivariance._trasl_equiv_check import traslation_equivariant_irrep

L = 4  # lattice side of the symmetry tests
D_MODEL = 6  # backbone channels
PAIRING_DIM = 5


def spins(shape=(L, L), n=3, seed=0, n_up=None):
    """n configurations (n, L0, L1, 1) with n_up up spins (Sz = 0 by default)."""
    n_sites = shape[0] * shape[1]
    n_up = n_sites // 2 if n_up is None else n_up
    rng = np.random.default_rng(seed)
    x = np.array(
        [rng.permutation([1.0] * n_up + [-1.0] * (n_sites - n_up)) for _ in range(n)]
    )
    return jnp.asarray(x.reshape(n, *shape, 1))


def perturbed(params, seed=0, scale=0.3):
    """Parameters off the initialisation (LayerNorm scale != 1, biases != 0)."""
    rng = np.random.default_rng(seed)
    return jax.tree.map(lambda a: a + scale * rng.standard_normal(a.shape), params)


def same_log(a, b, tol):
    """Equal complex logs: modulus and phase (mod 2 pi)."""
    a, b = np.asarray(a).ravel(), np.asarray(b).ravel()
    return np.allclose(a.real, b.real, atol=tol) and np.allclose(
        np.exp(1j * (a.imag - b.imag)), 1, atol=tol
    )


# ---------------------------------------------------------------------------
# Determinant and ordering sign against the fermionic Pfaffian
# ---------------------------------------------------------------------------


def pfaffian(a):
    """Pf of a skew-symmetric matrix by expansion along the first row."""
    n = a.shape[0]
    if n == 0:
        return 1.0
    rest = np.arange(1, n)
    return sum(
        (-1) ** (j - 1)
        * a[0, j]
        * pfaffian(a[np.ix_(rest[rest != j], rest[rest != j])])
        for j in range(1, n)
    )


def fermionic_amplitude(phi, s):
    """Pf[Phi^{s_i s_j}_ij] with Phi^{up down} = phi, Phi^{down up}_ij = -phi_ji and
    no equal-spin pairing (Eq. (3) of the article)."""
    up = s > 0
    a = np.where(up[:, None] & ~up[None, :], phi, 0.0)
    a = a - a.T  # (i down, j up): Phi^{down up}_ij = -phi_ji
    return pfaffian(a)


@pytest.mark.parametrize("n_sites", [2, 4, 6, 8])
def test_determinant_is_the_fermionic_pfaffian(n_sites):
    rng = np.random.default_rng(n_sites)
    phi = rng.standard_normal((5, n_sites, n_sites))
    s = spins((1, n_sites), n=5, seed=n_sites).reshape(5, n_sites)

    log_psi = np.asarray(log_projected_amplitude(jnp.asarray(phi), s)).ravel()

    reference = [fermionic_amplitude(p, np.asarray(si)) for p, si in zip(phi, s)]
    # exact identity Pf = (-1)^{sum r_a} det B (0-based sites); float64 rounding
    np.testing.assert_allclose(np.exp(log_psi), reference, rtol=1e-10)


def test_amplitude_is_zero_outside_sz0():
    n_sites = 8
    phi = jnp.asarray(np.random.default_rng(0).standard_normal((2, n_sites, n_sites)))
    s = spins((1, n_sites), n=2, n_up=n_sites // 2 + 1).reshape(2, n_sites)

    log_psi = log_projected_amplitude(phi, s)

    assert np.all(np.asarray(log_psi.real) == np.finfo(np.float64).min)
    assert np.all(np.asarray(log_psi.imag) == 0)


# ---------------------------------------------------------------------------
# The whole head against a numpy transcription of the module docstring
# ---------------------------------------------------------------------------


def np_layer_norm(x, p):
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + 1e-6) * p["scale"] + p["bias"]


def np_gelu(x):  # flax nn.gelu (tanh approximation)
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x**3)))


def np_site_vectors(p, x, lattice_size):
    """Token (a, b), site (u, v) inside it: component u t1 + v of the last Dense."""
    h = np_gelu(x @ p["Dense_0"]["kernel"] + p["Dense_0"]["bias"])
    y = h @ p["Dense_1"]["kernel"] + p["Dense_1"]["bias"]
    B, H, W, _ = y.shape
    t0, t1 = lattice_size[0] // H, lattice_size[1] // W
    out = np.zeros((B, *lattice_size, PAIRING_DIM))
    for a in range(H):
        for b in range(W):
            for u in range(t0):
                for v in range(t1):
                    k = (u * t1 + v) * PAIRING_DIM
                    out[:, a * t0 + u, b * t1 + v] = y[:, a, b, k : k + PAIRING_DIM]
    return out.reshape(B, -1, PAIRING_DIM)


def np_signs(name, r, c):
    """zeta_ij for sites i = (r, c) (rows) and j (columns)."""
    if name == "periodic":
        return np.ones((r.size, r.size))
    if name == "antiperiodic":
        return (-1.0) ** ((r[None, :] < r[:, None]) * 1 + (c[None, :] < c[:, None]))
    if name == "antiperiodic_y":
        return (-1.0) ** (r[None, :] < r[:, None])
    return (-1.0) ** (c[:, None] * (r[None, :] - r[:, None]))


def naive_log_psi(params, x, s, signs, lattice_size):
    p = params["params"]
    s = np.asarray(s).reshape(s.shape[0], -1)
    z = np_layer_norm(np.asarray(x), p["LayerNorm_0"])
    y_up = np_site_vectors(p["up"], z, lattice_size)
    y_down = np_site_vectors(p["down"], z, lattice_size)

    n0, n1 = lattice_size
    r, c = np.divmod(np.arange(n0 * n1), n1)
    w, decay = p["kernel"]["weights"], np.exp(p["kernel"]["log_decay_length"])
    kernel = np.zeros((n0 * n1, n0 * n1, PAIRING_DIM))
    for i in range(n0 * n1):
        for j in range(n0 * n1):
            dr, dc = (r[i] - r[j]) % n0, (c[i] - c[j]) % n1
            dist = np.hypot(min(dr, n0 - dr), min(dc, n1 - dc))
            kernel[i, j] = w[dr, dc] * np.exp(-dist / decay)
    zeta = np_signs(signs, r, c)

    out = []
    for b in range(s.shape[0]):
        phi = zeta * np.einsum("ic,ijc,jc->ij", y_up[b], kernel, y_down[b])
        up, down = np.flatnonzero(s[b] > 0), np.flatnonzero(s[b] < 0)
        sign, log_abs = np.linalg.slogdet(phi[np.ix_(up, down)])
        out.append(log_abs + 1j * np.pi * (sign * (-1) ** up.sum() < 0))
    return np.array(out)


NAIVE_CASES = [  # lattice, backbone grid (B, H, W, C): tokens of 1x1, 2x2, 2x1, 1x2
    ((4, 4), (3, 4, 4, D_MODEL)),
    ((4, 4), (3, 2, 2, D_MODEL)),
    ((4, 4), (3, 2, 4, D_MODEL)),
    ((2, 4), (3, 2, 2, D_MODEL)),
]


@pytest.mark.parametrize("signs", list(PAIRING_SIGNS))
@pytest.mark.parametrize("lattice_size, grid", NAIVE_CASES)
def test_head_matches_naive_formula(lattice_size, grid, signs):
    head = BackflowPairingHead(
        pairing_dim=PAIRING_DIM, hidden_dim=7, pairing_signs=signs
    )
    x = jnp.asarray(np.random.default_rng(1).standard_normal(grid))
    s = spins(lattice_size, n=grid[0], seed=2)
    p = perturbed(head.init(jax.random.key(0), x, s))

    log_psi = np.asarray(head.apply(p, x, s)).ravel()

    reference = naive_log_psi(jax.tree.map(np.asarray, p), x, s, signs, lattice_size)
    assert same_log(log_psi, reference, tol=1e-9)  # float64 rounding ~1e-13


# ---------------------------------------------------------------------------
# Momentum
# ---------------------------------------------------------------------------


def cvt3():
    return CvT3(
        n_CP_blocks=(1,),
        channels=(D_MODEL,),
        attn_heads=(2,),
        kernel=((3, 3),),
        strides=((1, 1),),
    )


def vit2d():
    return ViT2D(
        token_size=(2, 2), embedding_d=D_MODEL, n_heads=2, n_blocks=1, n_ffn_layers=1
    )


def checked_model(model, x):
    """Perturbed parameters and a jitted apply (one trace for the 17 calls)."""
    p = perturbed(model.init(jax.random.key(0), x))
    compiled = SimpleNamespace(apply=jax.jit(model.apply))
    assert np.all(np.isfinite(np.asarray(compiled.apply(p, x))))
    return p, compiled


@pytest.mark.parametrize("signs", list(PAIRING_SIGNS))
def test_sequential_state_has_zero_momentum(signs):
    """Equivariant backbone + BPH: log psi(T_r s) = log psi(s) for the 16 translations."""
    model = Sequential(
        Seq=(cvt3(), BackflowPairingHead(pairing_dim=PAIRING_DIM, pairing_signs=signs))
    )
    x = spins()
    p, compiled = checked_model(model, x)

    # float64 rounding of log psi ~ 1e-13; a broken symmetry moves it by O(1)
    assert traslation_equivariant_irrep(x, p, compiled, (0, 0), atol=1e-9)


def test_translation_sum_vanishes_off_zero_momentum():
    """sum_t e^{-ik.t} psi(T_t s) = 0 for k != 0: the bare state cannot be
    projected onto another momentum (Sequivariant multiplies it by f(z))."""
    model = Sequential(Seq=(cvt3(), BackflowPairingHead(pairing_dim=PAIRING_DIM)))
    x = spins(n=1)
    p, compiled = checked_model(model, x)
    shifts = [(a, b) for a in range(L) for b in range(L)]
    psi = np.array(
        [
            np.exp(complex(compiled.apply(p, jnp.roll(x, t, axis=(1, 2)))[0, 0]))
            for t in shifts
        ]
    )
    k = 2 * np.pi * np.array([1, 0]) / L

    projected = np.sum(np.exp(-1j * np.array(shifts) @ k) * psi)

    assert abs(projected) < 1e-10 * np.abs(psi).max()


@pytest.mark.parametrize("phase_mode", ["log", "angle"])
@pytest.mark.parametrize("irrep", [(0, 0), (2, 0), (1, 2)])
@pytest.mark.parametrize(
    "backbone, coset", [(cvt3, None), (vit2d, (2, 2))], ids=["CvT3", "ViT2D-2x2"]
)
def test_momentum_eigenstate_under_sequivariant(backbone, coset, irrep, phase_mode):
    """log psi(T_r s) = log psi(s) + i k.r for every k, with the phase factor of z."""
    model = Sequivariant(
        SeqV=(backbone(), BackflowPairingHead(pairing_dim=PAIRING_DIM)),
        irrep=irrep,
        coset=coset,
        phase_mode=phase_mode,
    )
    x = spins()
    p, compiled = checked_model(model, x)

    assert traslation_equivariant_irrep(x, p, compiled, irrep, atol=1e-9)


# ---------------------------------------------------------------------------
# Gradients, float32, construction from the configuration, errors
# ---------------------------------------------------------------------------


def test_gradients_are_finite():
    model = Sequential(Seq=(cvt3(), BackflowPairingHead(pairing_dim=PAIRING_DIM)))
    x = spins()
    p = model.init(jax.random.key(0), x)

    grads = jax.grad(lambda q: jnp.sum(model.apply(q, x).real))(p)

    assert all(np.all(np.isfinite(np.asarray(g))) for g in jax.tree.leaves(grads))


@pytest.fixture
def restore_float64():
    """The test switches the network to float32; float64 again afterwards."""
    yield
    precision.set_network_dtype("float64")


def test_float32_head_is_complex64_close_to_float64(restore_float64):
    head = BackflowPairingHead(pairing_dim=PAIRING_DIM)
    x = jnp.asarray(np.random.default_rng(3).standard_normal((3, L, L, D_MODEL)))
    s = spins()
    p = perturbed(head.init(jax.random.key(0), x, s))
    ref = head.apply(p, x, s)

    precision.set_network_dtype("float32")
    low = head.apply(
        jax.tree.map(lambda a: a.astype(jnp.float32), p), x.astype(jnp.float32), s
    )

    assert low.dtype == jnp.complex64
    # float32 LU of an 8x8 block: relative error ~1e-6 on |log psi| ~ 10
    assert same_log(low, ref, tol=1e-4)


@pytest.mark.parametrize("flux", ["Sequential", "Sequivariant"])
def test_built_by_neural_network(flux):
    storage = {
        "CvT3": {
            "n_CP_blocks": [1],
            "channels": [D_MODEL],
            "attn_heads": [2],
            "kernel": [[3, 3]],
            "strides": [[1, 1]],
            "final_architecture": None,
        },
        "BackflowPairingHead": {"pairing_dim": PAIRING_DIM, "pairing_signs": "pi_flux"},
    }
    body = {"CvT3": {}, "BackflowPairingHead": {}}
    if flux == "Sequivariant":
        body.update(irrep=[2, 0], phase_mode="log")
    setup = setup_from_template({flux: body}, storage, {})
    x = spins().reshape(-1, L * L)

    model = NeuralNetwork(
        copy.deepcopy(setup), lattice_size=(L, L), hilbert=nk.hilbert.Spin(0.5, L * L)
    ).model
    out = model.apply(model.init(jax.random.key(0), x), x)

    assert out.shape == (x.shape[0],) and out.dtype == jnp.complex128
    assert np.all(np.isfinite(np.asarray(out)))


def test_experiment_name_abbreviation():
    assert HEAD_ABBR["BackflowPairingHead"] == "BPH"


def test_needs_the_configuration():
    head = BackflowPairingHead(pairing_dim=PAIRING_DIM)
    x = jnp.ones((1, L, L, D_MODEL))
    with pytest.raises(ValueError, match="needs the spin configuration"):
        head.init(jax.random.key(0), x)


@pytest.mark.parametrize(
    "lattice_size, grid, signs, match",
    [
        ((4, 4), (3, 3), "periodic", "does not tile"),
        ((3, 3), (3, 3), "periodic", "odd number of sites"),
        ((2, 3), (2, 3), "pi_flux", "even sides"),
        ((4, 4), (4, 4), "flux", "expected one of"),
    ],
)
def test_invalid_setups_raise(lattice_size, grid, signs, match):
    head = BackflowPairingHead(pairing_dim=PAIRING_DIM, pairing_signs=signs)
    x = jnp.ones((1, *grid, D_MODEL))
    s = jnp.ones((1, *lattice_size, 1))
    with pytest.raises(ValueError, match=match):
        head.init(jax.random.key(0), x, s)


def test_nonpositive_decay_length_raises():
    head = BackflowPairingHead(pairing_dim=PAIRING_DIM, decay_length_init=0.0)
    x = jnp.ones((1, L, L, D_MODEL))
    with pytest.raises(ValueError, match="must be positive"):
        head.init(jax.random.key(0), x, spins(n=1))


# ---------------------------------------------------------------------------
# Mean-field bias: Phi = zeta (network) + beta g^DSL
# ---------------------------------------------------------------------------


def dsl_signs(L):
    """pairing_signs with the boundary conditions of g^DSL on L x L."""
    return "antiperiodic" if L % 4 == 0 else "antiperiodic_y"


@pytest.mark.parametrize("L", [4, 6])
def test_dsl_bias_alone_is_the_projected_dsl(L):
    """With the network output set to zero, psi = det(beta g^DSL) up to the sign."""
    head = BackflowPairingHead(
        pairing_dim=PAIRING_DIM, mean_field="dsl", pairing_signs=dsl_signs(L)
    )
    x = jnp.asarray(np.random.default_rng(5).standard_normal((3, L, L, D_MODEL)))
    s = spins((L, L), n=3, seed=6)
    p = perturbed(head.init(jax.random.key(0), x, s))
    p["params"]["up"]["Dense_1"] = jax.tree.map(
        jnp.zeros_like, p["params"]["up"]["Dense_1"]
    )

    log_psi = head.apply(p, x, s)

    beta = p["params"]["mean_field_weight"]
    g = dsl_pairing_function((L, L), eta_d=1.0, eta_xy=0.3)
    phi = jnp.broadcast_to(beta * jnp.asarray(g), (3, L * L, L * L))
    reference = log_projected_amplitude(phi, s.reshape(3, -1))
    assert same_log(log_psi, reference, tol=1e-9)


@pytest.mark.parametrize("L", [4, 6])
def test_dsl_biased_state_has_zero_momentum(L):
    head = BackflowPairingHead(
        pairing_dim=PAIRING_DIM, mean_field="dsl", pairing_signs=dsl_signs(L)
    )
    model = Sequential(Seq=(cvt3(), head))
    x = spins((L, L))
    p, compiled = checked_model(model, x)

    assert traslation_equivariant_irrep(x, p, compiled, (0, 0), atol=1e-9)


def test_dsl_bias_needs_its_boundary_conditions():
    head = BackflowPairingHead(pairing_dim=PAIRING_DIM, mean_field="dsl")
    x = jnp.ones((1, 6, 6, D_MODEL))
    with pytest.raises(ValueError, match='pairing_signs="antiperiodic_y"'):
        head.init(jax.random.key(0), x, spins((6, 6), n=1))


def test_unknown_mean_field_raises():
    head = BackflowPairingHead(pairing_dim=PAIRING_DIM, mean_field="rvb")
    with pytest.raises(ValueError, match="expected None or 'dsl'"):
        head.init(jax.random.key(0), jnp.ones((1, L, L, D_MODEL)), spins(n=1))
