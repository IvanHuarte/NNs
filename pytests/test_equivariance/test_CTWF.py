"""
CTWF (Chen, Naik and Heyl, arXiv:2503.10462) and PairComplexHead:
parameter counts of the paper, an independent NumPy evaluation of Fig. 1 and
Eq. (1), translation equivariance, momentum sectors under Sequivariant
"site", the 16-operation projection built by Hydra, and both precisions.

Run (CPU is enough):
    JAX_PLATFORMS=cpu .venv/bin/python -m pytest pytests/test_equivariance/test_CTWF.py -q
"""

import copy
import json
import math
import os
import sys
import types

import jax
import jax.numpy as jnp
import netket as nk
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))
from Hydra.label_utils import experiment_name
from Hydra.NN.Hydra import Hydra
from Hydra.NN.NN.FluxModules.Sequivariant import Sequivariant
from Hydra.NN.NN.SingleModules.CTWF import CTWF, PairComplexHead
from Hydra.NN.NN.Symm.C4v import c4v_images
from Hydra.NN.precision import set_network_dtype
from pytests.test_equivariance._trasl_equiv_check import (
    traslation_equivariant,
    traslation_equivariant_irrep,
)

SMALL = dict(n_blocks=2, channels=8, n_heads=2, head_dim=3)
GRID = (4, 6)  # non-square: the two lattice axes cannot be swapped unnoticed


def spins(shape, seed=0):
    return jax.random.choice(jax.random.key(seed), jnp.array([-1.0, 1.0]), shape)


def randomized(params, seed=1, scale=0.5):
    """Every leaf moved off its initialization (zero biases and P included)."""
    leaves, tree = jax.tree.flatten(params)
    keys = jax.random.split(jax.random.key(seed), len(leaves))
    return jax.tree.unflatten(
        tree,
        [
            a + scale * jax.random.normal(k, a.shape, a.dtype)
            for a, k in zip(leaves, keys)
        ],
    )


def n_parameters(model, lattice):
    shapes = jax.eval_shape(model.init, jax.random.key(0), jnp.ones((1, *lattice, 1)))
    return sum(leaf.size for leaf in jax.tree.leaves(shapes))


def jitted(model):
    """The equivariance helpers call model.apply; jit it once."""
    return types.SimpleNamespace(apply=jax.jit(model.apply))


def assert_same_log(actual, expected, atol):
    """Same complex logarithm: equal real parts and phases equal modulo 2 pi."""
    actual, expected = np.asarray(actual), np.asarray(expected)
    np.testing.assert_allclose(actual.real, expected.real, rtol=0, atol=atol)
    phase = np.exp(1j * (actual.imag - expected.imag))
    np.testing.assert_allclose(phase, np.ones_like(phase), rtol=0, atol=atol)


# ---------------------------------------------------------------------------
# Parameter counts of the paper


@pytest.mark.parametrize(
    "lattice, config, expected",
    [
        # 10x10 J1-J2 network of Fig. 2: "n = 5, c = 48, d = 12, h = 4, Np = 255440"
        ((10, 10), dict(n_blocks=5, channels=48, n_heads=4, head_dim=12), 255440),
        # Table I, 6x6, linear Q/K/V, conv IRFFN, RPE: c = 18, d = 9, h = 2, Np = 7884
        ((6, 6), dict(n_blocks=1, channels=18, n_heads=2, head_dim=9), 7884),
        # Table I, the same without RPE: Np = 7812 (its MACs equal the row above)
        (
            (6, 6),
            dict(
                n_blocks=1,
                channels=18,
                n_heads=2,
                head_dim=9,
                relative_positions=False,
            ),
            7812,
        ),
    ],
)
def test_parameter_count_of_the_paper(lattice, config, expected):
    assert n_parameters(CTWF(**config), lattice) == expected


# ---------------------------------------------------------------------------
# Independent evaluation of Fig. 1 and Eq. (1) with NumPy loops


def gelu(x):
    """GELU, tanh approximation."""
    return 0.5 * x * (1 + np.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3)))


def circular_conv(x, kernel, bias):
    """Cross-correlation on the torus: y[i, j] = sum_ab x[i+a-ca, j+b-cb] K[a, b] + bias."""
    H, W, _ = x.shape
    kh, kw = kernel.shape[:2]
    y = np.zeros((H, W, kernel.shape[-1]))
    for i in range(H):
        for j in range(W):
            for a in range(kh):
                for b in range(kw):
                    pixel = x[(i + a - (kh - 1) // 2) % H, (j + b - (kw - 1) // 2) % W]
                    y[i, j] += pixel @ kernel[a, b]
    return y + bias


def depthwise_conv(x, kernel, bias):
    """kernel (kh, kw, 1, C): every channel convolved with its own filter."""
    return np.stack(
        [
            circular_conv(x[..., c : c + 1], kernel[..., c : c + 1], bias[c])[..., 0]
            for c in range(x.shape[-1])
        ],
        axis=-1,
    )


def attention(x, p, n_heads, head_dim):
    """Eq. (1) per head with P_ij = p[(y_i - y_j) mod H, (x_i - x_j) mod W]."""
    H, W, C = x.shape
    tokens = x.reshape(H * W, C)
    out = np.zeros((H * W, n_heads * head_dim))
    for h in range(n_heads):
        cols = slice(h * head_dim, (h + 1) * head_dim)
        q = tokens @ p["query"]["kernel"][:, cols]
        k = tokens @ p["key"]["kernel"][:, cols]
        v = tokens @ p["value"]["kernel"][:, cols]
        logits = q @ k.T
        if "position_encoding" in p:
            for i in range(H * W):
                for j in range(H * W):
                    (yi, xi), (yj, xj) = divmod(i, W), divmod(j, W)
                    logits[i, j] += p["position_encoding"][
                        h, (yi - yj) % H, (xi - xj) % W
                    ]
        logits = logits / math.sqrt(head_dim)
        weights = np.exp(logits - logits.max(axis=1, keepdims=True))
        out[:, cols] = (weights / weights.sum(axis=1, keepdims=True)) @ v
    return (out @ p["out"]["kernel"]).reshape(H, W, C)


def ctwf_reference(params, s, n_blocks, n_heads, head_dim):
    """Fig. 1a for one configuration s (H, W, 1): the normalized output grid."""
    p = jax.tree.map(np.asarray, params["params"])
    x = circular_conv(s, p["embedding"]["kernel"], p["embedding"]["bias"])
    branches = []
    for i in range(n_blocks):
        conv = p[f"conv_unit{i}"]["conv"]
        ffn = p[f"irffn{i}"]
        branches += [
            lambda y, conv=conv: circular_conv(gelu(y), conv["kernel"], conv["bias"]),
            lambda y, a=p[f"attention{i}"]: attention(y, a, n_heads, head_dim),
            lambda y, f=ffn: (
                gelu(
                    depthwise_conv(
                        gelu(y @ f["expand"]["kernel"] + f["expand"]["bias"]),
                        f["depthwise"]["kernel"],
                        f["depthwise"]["bias"],
                    )
                )
                @ f["project"]["kernel"]
                + f["project"]["bias"]
            ),
        ]
    for k, branch in enumerate(branches):
        x = x + branch(x / math.sqrt(k + 1))  # Norm: expected std at initialization
    return x / math.sqrt(len(branches) + 1)


def pair_complex_reference(x):
    half = x.shape[-1] // 2
    return np.log(np.exp(x[..., :half] + 1j * x[..., half:]).sum(axis=-1))


@pytest.mark.parametrize("relative_positions", [True, False])
def test_matches_independent_numpy_evaluation(relative_positions):
    model = CTWF(**SMALL, relative_positions=relative_positions)
    s = spins((2, *GRID, 1))
    params = randomized(model.init(jax.random.key(0), s))
    grid = np.asarray(model.apply(params, s))
    for b in range(s.shape[0]):
        expected = ctwf_reference(
            params,
            np.asarray(s[b]),
            SMALL["n_blocks"],
            SMALL["n_heads"],
            SMALL["head_dim"],
        )
        # float64 roundoff: |x| <~ 1e3, observed |difference| <~ 1e-12
        np.testing.assert_allclose(grid[b], expected, rtol=1e-11, atol=1e-11)
    assert_same_log(
        PairComplexHead().apply({}, grid), pair_complex_reference(grid), atol=1e-11
    )


# ---------------------------------------------------------------------------
# Symmetry


def test_backbone_is_translation_equivariant():
    model = CTWF(**SMALL)
    s = spins((2, *GRID, 1))
    params = randomized(model.init(jax.random.key(0), s))
    assert traslation_equivariant(s, params, jitted(model), atol=1e-10)


@pytest.mark.parametrize("irrep", [(0, 0), (2, 3), (1, 2), (3, 5)])
def test_site_projection_gives_every_momentum(irrep):
    """psi_k(T_t s) = exp(i k.t) psi_k(s) on the 4x6 torus, k = 2 pi n / L."""
    model = Sequivariant(
        SeqV=(CTWF(**SMALL), PairComplexHead()), irrep=irrep, phase_mode="site"
    )
    s = spins((3, *GRID, 1), seed=2)
    params = randomized(model.init(jax.random.key(0), s))
    assert traslation_equivariant_irrep(s, params, jitted(model), irrep, atol=1e-9)


def test_per_site_head_needs_site_mode():
    model = Sequivariant(
        SeqV=(CTWF(**SMALL), PairComplexHead()), irrep=(0, 0), phase_mode="log"
    )
    with pytest.raises(ValueError, match='phase_mode "site"'):
        model.init(jax.random.key(0), spins((1, *GRID, 1)))


def test_head_needs_an_even_number_of_channels():
    with pytest.raises(ValueError, match="even number of channels"):
        PairComplexHead().apply({}, jnp.ones((1, 2, 2, 5)))


# ---------------------------------------------------------------------------
# Hydra: configuration, registration and the 16 operations of the paper

L = 4
STORAGE = {
    "CTWF": dict(SMALL, kernel=[3, 3], relative_positions=True),
    "PairComplexHead": {},
}
PAPER_WRAPPERS = {  # outermost first: C4v A1, spin flip even
    "C4v": {"on": True, "irrep": "A1"},
    "Traslation": {
        "on": False,
        "irrep": [0, 0],
        "use_anchor": False,
        "save_memory": False,
    },
    "Z2": {"on": True, "trivial_Z2": True, "symm_modulus": False},
}
TEMPLATE = {
    "Sequivariant": {
        "CTWF": {},
        "PairComplexHead": {},
        "irrep": [0, 0],
        "phase_mode": "site",
    }
}


def build(storage=STORAGE, lattice=(L, L)):
    config = {
        "print_arch": False,
        "load_model": {"parameters": False, "sampler": False},
        "storage": copy.deepcopy(storage),
        "symm_wrapper": copy.deepcopy(PAPER_WRAPPERS),
        "selection": "CTWFPC000",
        "CTWFPC000": {"stage0": {"template": copy.deepcopy(TEMPLATE)}},
    }
    n_sites = lattice[0] * lattice[1]
    return Hydra(config, lattice_size=lattice, hilbert=nk.hilbert.Spin(0.5, n_sites))


def test_repository_config_builds_the_paper_network():
    """config3 storage "CTWF" is the 10x10 network of the paper, wrappers included."""
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
    with open(os.path.join(root, "config3_Hydra_NN.json")) as f:
        storage = json.load(f)["storage"]
    hydra = build({k: storage[k] for k in ("CTWF", "PairComplexHead")}, (10, 10))
    assert hydra.n_params == 255440  # the count the pipeline prints


def test_hydra_projection_is_invariant_under_the_16_operations():
    """C4v (A1) x spin flip (even) x translations (k = 0): psi(g s) = psi(s)."""
    model = build().model
    s = spins((4, L * L), seed=3)
    params = randomized(model.init(jax.random.key(0), s))
    log_psi = jax.jit(model.apply)

    reference = log_psi(params, s)
    assert reference.shape == (4,) and np.all(np.isfinite(reference))
    grid = s.reshape(-1, L, L, 1)
    images = [*c4v_images(grid), -grid, jnp.roll(grid, (1, 3), axis=(1, 2))]
    for image in images:
        assert_same_log(log_psi(params, image.reshape(-1, L * L)), reference, 1e-9)
    # not a constant: two configurations of different orbits differ
    assert not np.allclose(reference[0], reference[1])


def test_experiment_name():
    assert experiment_name("CTWF", "PairComplexHead", (0, 0), 0) == "CTWFPC000"


# ---------------------------------------------------------------------------
# Precision


@pytest.fixture
def network_dtype(request):
    set_network_dtype(request.param)
    yield request.param
    set_network_dtype("float64")


@pytest.mark.parametrize(
    "network_dtype, real, cplx",
    [("float64", jnp.float64, jnp.complex128), ("float32", jnp.float32, jnp.complex64)],
    indirect=["network_dtype"],
)
def test_dtypes_shapes_and_finite_output(network_dtype, real, cplx):
    backbone, head = CTWF(**SMALL), PairComplexHead()
    s = spins((5, *GRID, 1), seed=4)
    params = backbone.init(jax.random.key(0), s)
    assert {leaf.dtype for leaf in jax.tree.leaves(params)} == {jnp.dtype(real)}

    grid = backbone.apply(params, s)
    assert grid.shape == (5, *GRID, SMALL["channels"]) and grid.dtype == real
    per_site = head.apply({}, grid)
    assert per_site.shape == (5, *GRID) and per_site.dtype == cplx

    model = Sequivariant(SeqV=(backbone, head), irrep=(1, 2), phase_mode="site")
    log_psi = model.apply(model.init(jax.random.key(0), s), s)
    assert log_psi.shape == (5, 1) and np.all(np.isfinite(np.asarray(log_psi)))


def test_float32_follows_float64():
    """
    Same parameters, log psi in float32 and float64 (initialization, |log psi| ~ 5):
    float32 roundoff, eps ~ 1.2e-7 times |log psi| times ~10 operations, stays
    below 1e-5 (observed 2e-7).
    """
    backbone, s = CTWF(**SMALL), spins((5, *GRID, 1), seed=5)
    model = Sequivariant(
        SeqV=(backbone, PairComplexHead()), irrep=(0, 0), phase_mode="site"
    )
    params = model.init(jax.random.key(0), s)
    log_psi64 = np.asarray(model.apply(params, s))
    set_network_dtype("float32")
    try:
        params32 = jax.tree.map(lambda a: a.astype(jnp.float32), params)
        log_psi32 = np.asarray(model.apply(params32, s))
    finally:
        set_network_dtype("float64")
    assert_same_log(log_psi32, log_psi64, atol=1e-5)
