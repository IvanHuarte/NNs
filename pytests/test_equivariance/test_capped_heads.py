"""
Heads with a bounded log-modulus, next to OutputHead (OH):

    BoundedOutputHead (BOH)  log psi = s tanh(a(z) / s) + i phi(z),
                             a(z) = sum_j log cosh(u_j.z + c_j),
                             phi(z) = sum_j log cosh(w_j.z + d_j), real parameters;
    CappedOutputHead (COH)   L(z) = log c + sum_j log cosh(w_j.z + b_j), complex w, b,
                             log psi = cap(Re L) + i Im L,
                             cap(x) = x (x <= 0), s tanh(x / s) (x > 0);

with s = scale_per_site * N (0.4 N by default, N = Lx Ly sites) and z the
LayerNorm of the sum over tokens, as in OH; and, without pooling,

    CapCoshHead (CCH)        log psi = s tanh(a / s) + i phi,
                             a = sum_t sum_j log cosh(u_j.x_t + c_j),
                             phi = sum_t sum_j log cosh(w_j.x_t + d_j),
                             x_t the tokens as they come, real parameters.

Run (CPU is enough):
    JAX_PLATFORMS=cpu .venv/bin/python -m pytest pytests/test_equivariance/test_capped_heads.py -q
"""

import copy
import json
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
from Hydra.label_utils import experiment_name
from Hydra.NN import precision
from Hydra.NN.NeuralNetwork import NeuralNetwork
from Hydra.NN.NN.FluxModules.Sequivariant import Sequivariant
from Hydra.NN.NN.SingleModules.CNNLiang import CNNLiangBlock
from Hydra.NN.NN.SingleModules.CvT3 import CvT3
from Hydra.NN.NN.SingleModules.FluxFunc import (
    BoundedOutputHead,
    CapCoshHead,
    CappedOutputHead,
    ComplexHead,
    OutputHead,
    cap_log_modulus,
)
from Hydra.NN.NN.SingleModules.ViT2D import ViT2D
from Hydra.NN.utils import make_setup_serializable, setup_from_template
from pytests.test_equivariance._trasl_equiv_check import traslation_equivariant_irrep

L = 6  # lattice side of the symmetry, float32 and construction tests
S_DEFAULT = 0.4 * L * L  # s of a head on the L x L lattice with the default scale
D_MODEL = 8
FEATURES = (4, 3, 3, 6)  # (B, H, W, C): token grid of ViT2D 2x2 tokens on 6x6
HEADS = {"BOH": BoundedOutputHead, "COH": CappedOutputHead}
# CCH has no LayerNorm on its input: large inputs saturate it (own bound test)
ALL_HEADS = {**HEADS, "CCH": CapCoshHead}


def features(shape=FEATURES, seed=0):
    return jnp.asarray(np.random.default_rng(seed).standard_normal(shape))


def spins(n=4, seed=0):
    """n configurations of the L x L lattice with Sz = 0, (n, L, L, 1)."""
    x = np.tile(np.array([1.0, -1.0] * (L * L // 2)), (n, 1))
    rng = np.random.default_rng(seed)
    for row in x:
        rng.shuffle(row)
    return jnp.asarray(x.reshape(n, L, L, 1))


def same_log(a, b, tol=1e-9):
    """Equal complex logs: modulus and phase (mod 2 pi)."""
    a, b = np.asarray(a).ravel(), np.asarray(b).ravel()
    return np.allclose(a.real, b.real, atol=tol) and np.allclose(
        np.exp(1j * (a.imag - b.imag)), 1, atol=tol
    )


def perturbed(params, seed=0, scale=0.5):
    """Parameters off the initialisation: biases, log c and LayerNorm bias != 0,
    LayerNorm scale != 1, so that the reference checks every parameter."""
    rng = np.random.default_rng(seed)
    return jax.tree.map(lambda a: a + scale * rng.standard_normal(a.shape), params)


def scaled(params, factor):
    """Every parameter times factor: preactivations ~ factor^2."""
    return jax.tree.map(lambda a: factor * a, params)


# ---------------------------------------------------------------------------
# Reference in numpy, written from the formulas of the module docstring
# ---------------------------------------------------------------------------


def np_pooled(p, x):
    """flax LayerNorm (epsilon 1e-6) of the sum over tokens: (B, ..., C) -> (B, C)."""
    x = np.asarray(x)
    x = x.reshape(x.shape[0], -1, x.shape[-1]).sum(axis=1)
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    ln = p["LayerNorm_0"]
    return (x - mu) / np.sqrt(var + 1e-6) * ln["scale"] + ln["bias"]


def np_sum_log_cosh(y):
    return np.log(np.cosh(y)).sum(axis=-1)


def np_cap(x, s):
    return np.where(x > 0, s * np.tanh(x / s), x)


def naive_boh_log_psi(params, x, s):
    p = params["params"]
    z = np_pooled(p, x)
    a = np_sum_log_cosh(z @ p["modulus"]["kernel"] + p["modulus"]["bias"])
    phi = np_sum_log_cosh(z @ p["phase"]["kernel"] + p["phase"]["bias"])
    return s * np.tanh(a / s) + 1j * phi


def naive_coh_uncapped(params, x):
    """L(z) = log c + sum_j log cosh(w_j.z + b_j), before the cap."""
    p = params["params"]
    k, b = p["CDense_0"]["ckernel"], p["CDense_0"]["cbias"]
    y = np_pooled(p, x) @ (k[..., 0] + 1j * k[..., 1]) + (b[:, 0] + 1j * b[:, 1])
    return p["log_c"] + np_sum_log_cosh(y)


def naive_cch_log_psi(params, x, s):
    p = params["params"]
    tokens = np.asarray(x).reshape(x.shape[0], -1, x.shape[-1])

    def token_sum(dense):
        return np_sum_log_cosh(tokens @ dense["kernel"] + dense["bias"]).sum(axis=1)

    return s * np.tanh(token_sum(p["modulus"]) / s) + 1j * token_sum(p["phase"])


# lattice (s = 0.4 N: 1.6 saturates the tanh, 14.4 is the 6x6 of the runs),
# explicit scale_per_site and token layout (grid or flattened tokens)
REFERENCE_CASES = [
    ((2, 2), None, (8, 3, 3, 6)),
    ((L, L), None, (8, 3, 3, 6)),
    ((2, 3), 0.25, (8, 5, 6)),
]


@pytest.mark.parametrize("lattice_size, scale_per_site, shape", REFERENCE_CASES)
def test_boh_matches_naive_formula(lattice_size, scale_per_site, shape):
    kw = {} if scale_per_site is None else {"scale_per_site": scale_per_site}
    head = BoundedOutputHead(d_model=D_MODEL, lattice_size=lattice_size, **kw)
    x = features(shape)
    p = perturbed(head.init(jax.random.key(0), x))
    s = (scale_per_site or 0.4) * np.prod(lattice_size)

    out = head.apply(p, x)

    assert out.shape == (shape[0], 1) and out.dtype == jnp.complex128
    # The phase phi is real (not taken mod 2 pi): compared as is.
    np.testing.assert_allclose(out[:, 0], naive_boh_log_psi(p, x, s), atol=1e-10)


@pytest.mark.parametrize("lattice_size, scale_per_site, shape", REFERENCE_CASES)
def test_coh_matches_naive_formula(lattice_size, scale_per_site, shape):
    kw = {} if scale_per_site is None else {"scale_per_site": scale_per_site}
    head = CappedOutputHead(d_model=D_MODEL, lattice_size=lattice_size, **kw)
    x = features(shape, seed=1)
    p = perturbed(head.init(jax.random.key(1), x), seed=1)
    # log c at minus the median of Re L: half of the batch on each side of the cap
    log_l = naive_coh_uncapped(p, x)
    log_c = p["params"]["log_c"] - np.median(log_l.real)
    p = {"params": {**p["params"], "log_c": jnp.asarray(log_c)}}
    log_l = naive_coh_uncapped(p, x)
    assert (log_l.real > 0).any() and (log_l.real <= 0).any()
    s = (scale_per_site or 0.4) * np.prod(lattice_size)

    out = head.apply(p, x)

    assert out.shape == (shape[0], 1) and out.dtype == jnp.complex128
    # Im L is a sum of complex logs: equal modulo 2 pi only.
    assert same_log(out, np_cap(log_l.real, s) + 1j * log_l.imag)


@pytest.mark.parametrize("lattice_size, scale_per_site, shape", REFERENCE_CASES)
def test_cch_matches_naive_formula(lattice_size, scale_per_site, shape):
    kw = {} if scale_per_site is None else {"scale_per_site": scale_per_site}
    head = CapCoshHead(d_model=D_MODEL, lattice_size=lattice_size, **kw)
    x = 0.1 * features(
        shape, seed=2
    )  # a/s of order 1: the tanh is neither linear nor flat
    p = head.init(jax.random.key(2), x)
    s = (scale_per_site or 0.4) * np.prod(lattice_size)

    out = head.apply(p, x)

    assert out.shape == (shape[0], 1) and out.dtype == jnp.complex128
    np.testing.assert_allclose(out[:, 0], naive_cch_log_psi(p, x, s), atol=1e-10)


def test_cch_is_a_sum_of_per_token_terms():
    """No pooling: the same tokens twice give twice the uncapped a and phi (with s
    so large that the tanh is the identity to 1e-12)."""
    head = CapCoshHead(d_model=D_MODEL, lattice_size=(L, L), scale_per_site=1e9)
    x = features((4, 9, 6))
    p = perturbed(head.init(jax.random.key(5), x), seed=5)

    once = head.apply(p, x)
    twice = head.apply(p, jnp.concatenate([x, x], axis=1))

    np.testing.assert_allclose(twice, 2 * once, rtol=1e-12)


# ---------------------------------------------------------------------------
# Bounds of the log-modulus
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", HEADS)
@pytest.mark.parametrize("factor", [1.0, 1e4])
def test_log_modulus_bounded_by_s_for_huge_inputs(name, factor):
    """Re log psi <= s, and >= 0 for BOH (a(z) >= 0). The bound is open, s is
    reached only by rounding: tanh(t) = 1 in float64 for t > 19."""
    head = HEADS[name](d_model=D_MODEL, lattice_size=(L, L))
    x = 1e6 * features((8, 3, 3, 6))  # LayerNorm removes the 1e6: factor makes z large
    p = scaled(perturbed(head.init(jax.random.key(3), x)), factor)

    re = np.asarray(head.apply(p, x).real)

    if factor == 1.0:
        assert np.all(re < S_DEFAULT)
    else:  # every sample saturated: preactivations ~ 1e8
        np.testing.assert_allclose(re, S_DEFAULT, rtol=1e-12)
    assert np.all(re <= S_DEFAULT)
    if name == "BOH":
        assert np.all(re >= 0)


@pytest.mark.parametrize("factor", [1.0, 1e3])
def test_cch_log_modulus_in_zero_to_s(factor):
    """0 <= Re log psi <= s (a >= 0); huge tokens saturate it to s."""
    head = CapCoshHead(d_model=D_MODEL, lattice_size=(L, L))
    x = factor * features((8, 3, 3, 6))
    p = perturbed(head.init(jax.random.key(3), x))

    re = np.asarray(head.apply(p, x).real)

    assert np.all(re >= 0) and np.all(re <= S_DEFAULT)
    if factor > 1:
        np.testing.assert_allclose(re, S_DEFAULT, rtol=1e-12)


def test_coh_is_exactly_l_below_the_cap():
    """Re L <= 0: the output is L = log c + ComplexHead(z), bit for bit. Re L > 0:
    Im L untouched and 0 < cap(Re L) < Re L."""
    head = CappedOutputHead(d_model=D_MODEL, lattice_size=(L, L))
    x = features((16, 3, 3, 6), seed=2)
    p = perturbed(head.init(jax.random.key(2), x), seed=2)["params"]
    complex_head = {k: p[k] for k in ("LayerNorm_0", "CDense_0")}
    sum_log_cosh = ComplexHead(d_model=D_MODEL).apply({"params": complex_head}, x)
    # log c at minus the median of Re L: half of the batch on each side of the cap
    p = {**p, "log_c": -jnp.median(sum_log_cosh.real)}
    log_l = np.asarray(p["log_c"] + sum_log_cosh)
    below = log_l.real <= 0
    assert below.any() and (~below).any()

    out = np.asarray(head.apply({"params": p}, x))

    np.testing.assert_array_equal(out[below], log_l[below])
    np.testing.assert_array_equal(out[~below].imag, log_l[~below].imag)
    assert np.all(out[~below].real > 0) and np.all(
        out[~below].real < log_l[~below].real
    )


# ---------------------------------------------------------------------------
# cap(x)
# ---------------------------------------------------------------------------

S_CAP = 2.0


def cap(x):
    return cap_log_modulus(x, S_CAP)


def test_cap_continuous_at_zero_with_slope_one_on_both_sides():
    slope = jax.grad(cap)

    assert cap(0.0) == 0.0
    for x in (-1e-9, 0.0, 1e-9):
        assert slope(x) == pytest.approx(1.0, abs=1e-12)
    assert cap(1e-6) == pytest.approx(1e-6, rel=1e-9)  # s tanh(x/s) = x - x^3/(3 s^2)
    assert cap(-1e-6) == -1e-6


def test_cap_monotone_identity_below_zero_bounded_by_s():
    # x / s up to 15: tanh still below 1 in float64, so cap < s holds strictly
    xs = jnp.linspace(-30.0, 30.0, 6001)
    ys = np.asarray(cap(xs))
    slopes = np.asarray(jax.vmap(jax.grad(cap))(xs))
    # strict only up to 5 s: beyond, sech^2 * dx is below the float64 spacing of s
    moderate = np.abs(np.asarray(xs)) <= 5 * S_CAP

    assert np.all(np.diff(ys) >= 0) and np.all(np.diff(ys[moderate]) > 0)
    assert np.all(slopes >= 0) and np.all(slopes[moderate] > 0)
    np.testing.assert_array_equal(ys[xs <= 0], np.asarray(xs)[xs <= 0])
    assert np.all(ys < S_CAP)


# ---------------------------------------------------------------------------
# Gradients
# ---------------------------------------------------------------------------


def all_finite(tree):
    return all(np.all(np.isfinite(np.asarray(v))) for v in jax.tree.leaves(tree))


@pytest.mark.parametrize("name", ALL_HEADS)
@pytest.mark.parametrize("factor", [1e2, 1e5])
def test_gradients_finite_in_the_saturated_tanh_branch(name, factor):
    head = ALL_HEADS[name](d_model=D_MODEL, lattice_size=(L, L))
    x = features()
    p = scaled(perturbed(head.init(jax.random.key(0), x)), factor)
    np.testing.assert_allclose(head.apply(p, x).real, S_DEFAULT, rtol=1e-12)

    for part in (jnp.real, jnp.imag):
        grads = jax.grad(
            lambda q, y, part=part: jnp.sum(part(head.apply(q, y))), argnums=(0, 1)
        )(p, x)
        assert all_finite(grads)


def test_coh_gradient_far_below_the_cap_is_the_identity():
    """Re L ~ -1e6: the tanh branch of the where is masked; d Re log psi / d log c = 1
    per sample, finite everywhere."""
    head = CappedOutputHead(d_model=D_MODEL, lattice_size=(L, L))
    x = features()
    p = perturbed(head.init(jax.random.key(0), x))
    p = {"params": {**p["params"], "log_c": jnp.asarray(-1e6)}}

    grads = jax.grad(lambda q: jnp.sum(head.apply(q, x).real))(p)

    assert all_finite(grads)
    assert grads["params"]["log_c"] == x.shape[0]


# ---------------------------------------------------------------------------
# Translations under Sequivariant (6x6), as with OH
# ---------------------------------------------------------------------------

BACKBONES = {  # backbone, coset: ViT2D needs the coset of its 2x2 tokens
    "ViT2D": (
        lambda: ViT2D(
            token_size=(2, 2),
            embedding_d=D_MODEL,
            n_heads=2,
            n_blocks=1,
            n_ffn_layers=1,
        ),
        (2, 2),
    ),
    "CvT3": (
        lambda: CvT3(
            n_CP_blocks=(1,),
            channels=(D_MODEL,),
            attn_heads=(2,),
            kernel=((3, 3),),
            strides=((1, 1),),
        ),
        None,
    ),
    # the equivariant CNN: CNNLiang block without pooling
    "CNNLiang": (
        lambda: CNNLiangBlock(
            M1_channels=D_MODEL, M2_channels=D_MODEL, window_pooling=1
        ),
        None,
    ),
}
PSI_ZERO = np.finfo(np.float64).min  # Sequivariant's log psi where |z| < eps
SYMMETRY_HEADS = {
    "OH": lambda: OutputHead(d_model=D_MODEL),  # control
    "BOH": lambda: BoundedOutputHead(d_model=D_MODEL, lattice_size=(L, L)),
    "COH": lambda: CappedOutputHead(d_model=D_MODEL, lattice_size=(L, L)),
    "CCH": lambda: CapCoshHead(d_model=D_MODEL, lattice_size=(L, L)),
}


@pytest.mark.parametrize("irrep", [(0, 0), (1, 2)])
@pytest.mark.parametrize("head", SYMMETRY_HEADS)
@pytest.mark.parametrize("backbone", BACKBONES)
def test_momentum_eigenstate_under_sequivariant(backbone, head, irrep):
    """log psi(T_r x) = log psi(x) + i k.r for the 36 translations of the 6x6 lattice."""
    make_backbone, coset = BACKBONES[backbone]
    model = Sequivariant(
        SeqV=(make_backbone(), SYMMETRY_HEADS[head]()), irrep=irrep, coset=coset
    )
    x = spins()
    # Generic parameters: the CNNLiang block is linear, so with its zero init
    # biases z = 0 at k = 0 on every Sz = 0 configuration.
    p = perturbed(model.init(jax.random.key(0), x))
    compiled = SimpleNamespace(apply=jax.jit(model.apply))  # 37 calls, one trace
    # psi = 0 (log psi = finfo.min where |z| < eps) would make the check empty
    assert np.all(np.asarray(compiled.apply(p, x).real) > PSI_ZERO / 2)

    # float64 rounding of log psi ~ 1e-14; a broken symmetry moves it by ~1e-2
    assert traslation_equivariant_irrep(x, p, compiled, irrep, atol=1e-9)


# ---------------------------------------------------------------------------
# Construction by NeuralNetwork and the saveNload path
# ---------------------------------------------------------------------------


def stored_setup(head):
    """Stage setup as Hydra stores it: Sequivariant(ViT2D, head), coset 2x2."""
    storage = {
        "ViT2D": {
            "token_size": [2, 2],
            "embedding_d": D_MODEL,
            "n_heads": 2,
            "n_blocks": 1,
            "n_ffn_layers": 1,
            "final_architecture": None,
        },
        head: {"d_model": D_MODEL},
    }
    template = {
        "Sequivariant": {"ViT2D": {}, head: {}, "irrep": [1, 2], "coset": [2, 2]}
    }
    return setup_from_template(template, storage, {})


@pytest.mark.parametrize(
    "head", ["BoundedOutputHead", "CappedOutputHead", "CapCoshHead"]
)
def test_built_by_neural_network_and_reloaded_without_hilbert(head):
    setup = stored_setup(head)
    x = spins().reshape(-1, L * L)

    built = NeuralNetwork(
        copy.deepcopy(setup),
        lattice_size=(L, L),
        hilbert=nk.hilbert.Spin(0.5, L * L),
    ).model
    p = built.init(jax.random.key(0), x)
    out = built.apply(p, x)

    assert built.NN.SeqV[-1].lattice_size == (L, L)  # injected (LATTICE_SIZE)
    assert out.shape == (x.shape[0],) and out.dtype == jnp.complex128
    assert np.all(np.isfinite(np.asarray(out)))
    # saveNload.load_vstate: setup read from JSON, lattice size from the CM block
    # (a JSON list), no hilbert
    from_json = json.loads(json.dumps(make_setup_serializable(setup)))
    loaded = NeuralNetwork(from_json, lattice_size=[L, L]).model
    assert loaded.NN.SeqV[-1].lattice_size == (L, L)
    np.testing.assert_array_equal(loaded.apply(p, x), out)


# ---------------------------------------------------------------------------
# float32 network (config0 "network_dtype")
# ---------------------------------------------------------------------------


@pytest.fixture
def restore_float64():
    """The test switches the network to float32; float64 again afterwards."""
    yield
    precision.set_network_dtype("float64")


@pytest.mark.parametrize("name", ALL_HEADS)
def test_float32_head_is_complex64_close_to_float64(name, restore_float64):
    head = ALL_HEADS[name](d_model=D_MODEL, lattice_size=(2, 2))  # s = 1.6: tanh active
    x = features()
    p = perturbed(head.init(jax.random.key(4), x))
    ref = head.apply(p, x)

    precision.set_network_dtype("float32")
    low = head.apply(
        jax.tree.map(lambda a: a.astype(jnp.float32), p), x.astype(jnp.float32)
    )

    assert low.dtype == jnp.complex64
    assert same_log(low, ref, tol=1e-5)  # |log psi| <= 17: measured error <= 3e-6


@pytest.mark.parametrize("name", ALL_HEADS)
def test_float32_vit2d_model_through_state_kwargs(name, restore_float64):
    """The MCState path: float64 parameters, float32 network, complex128 output
    (Sequivariant adds the phase of z in complex128, as with OH)."""
    make_backbone, coset = BACKBONES["ViT2D"]
    model = Sequivariant(
        SeqV=(make_backbone(), SYMMETRY_HEADS[name]()), irrep=(1, 2), coset=coset
    )
    x = spins()
    p = model.init(jax.random.key(0), x)
    ref = model.apply(p, x)

    precision.set_network_dtype("float32")
    kw = precision.state_kwargs(model)
    variables = kw["init_fun"](jax.random.key(0), x)
    low = kw["apply_fun"](variables, x)

    assert all(v.dtype == jnp.float64 for v in jax.tree.leaves(variables))
    assert low.dtype == jnp.complex128 and np.all(np.isfinite(np.asarray(low)))
    assert same_log(low, ref, tol=1e-5)  # ViT2D, 1 block: measured error <= 1e-6


# ---------------------------------------------------------------------------
# Labels, validation
# ---------------------------------------------------------------------------


def test_experiment_name_abbreviations():
    assert experiment_name("ViT2D", "BoundedOutputHead", (0, 0)) == "ViT2DBOH000"
    assert experiment_name("CvT3", "CappedOutputHead", (2, 2), 1) == "CvT3COH221"
    assert experiment_name("ViT2D", "CapCoshHead", (0, 0)) == "ViT2DCCH000"


@pytest.mark.parametrize("scale_per_site", [0.0, -0.4])
@pytest.mark.parametrize("name", ALL_HEADS)
def test_nonpositive_scale_per_site_raises(name, scale_per_site):
    head = ALL_HEADS[name](
        d_model=D_MODEL, lattice_size=(L, L), scale_per_site=scale_per_site
    )
    with pytest.raises(ValueError):
        head.init(jax.random.key(0), features())


def test_boh_default_init_starts_far_from_saturation():
    """6x6, d_model 60, 60 channels: sech^2(a/s) > 0.9 at init (0.18 with xavier)."""
    head = BoundedOutputHead(d_model=60, lattice_size=(6, 6))
    x = features(shape=(16, 3, 3, 60))
    a_over_s = np.arctanh(
        np.asarray(head.apply(head.init(jax.random.key(0), x), x)).real / 14.4
    )
    assert np.all(a_over_s > 0)
    assert np.all(1 / np.cosh(a_over_s) ** 2 > 0.9)


def test_init_scale_one_is_xavier_uniform():
    """Learning test: variance_scaling(1, fan_avg, uniform) is xavier_uniform."""
    key, shape = jax.random.key(0), (7, 5)
    scaled = jax.nn.initializers.variance_scaling(1.0, "fan_avg", "uniform")(key, shape)
    np.testing.assert_array_equal(
        scaled, jax.nn.initializers.glorot_uniform()(key, shape)
    )
