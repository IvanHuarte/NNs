"""
ContrastCap: bound on the contrast with the Neel state of the whole symmetrized amplitude,

    c(x) = log|psi(x)| - log|psi(Neel)|,
    log psi_capped(x) = s tanh(c(x) / s) + i arg psi(x)     ("symmetric"),
                        cap(c(x)) + i arg psi(x)             ("upper"),

with s = scale_per_site * N.

Run (CPU is enough):
    JAX_PLATFORMS=cpu .venv/bin/python -m pytest pytests/test_equivariance/test_ContrastCap.py -q
"""

import os
import sys

import jax
import jax.numpy as jnp
import netket as nk
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))
from Hydra.NN import REGISTRY_SYMM, precision, symm_submodule_dict
from Hydra.NN.Hydra import Hydra
from Hydra.NN.NN.Symm.ContrastCap import ContrastCap

L = 4  # 4x4: ViT2D tokens 2x2 + coset 2x2 give the full-lattice momentum
N = L * L
SCALE = 0.02  # s = 0.32: |c| ~ 1-2 s here, so the tanh is far from linear but not flat
HEAD_STORAGE = {
    "OutputHead": {"d_model": 6, "only_phase": False},
    "SpinMPSHead": {
        "bond_dim": 3,
        "n_mps": 2,
        "init_scale": 0.3,
        "features": 4,
        "token_size": [2, 2],
    },
}


def config(head, symm_wrapper):
    storage = {
        "ViT2D": {
            "token_size": [2, 2],
            "embedding_d": 8,
            "n_heads": 2,
            "n_blocks": 1,
            "n_ffn_layers": 1,
            "final_architecture": None,
        },
        head: HEAD_STORAGE[head],
    }
    return {
        "print_arch": False,
        "load_model": {"parameters": False, "sampler": False},
        "storage": storage,
        "symm_wrapper": symm_wrapper,
        "selection": "T",
        "T": {
            "stage0": {
                "template": {
                    "Sequivariant": {
                        "ViT2D": {},
                        head: {},
                        "irrep": [0, 0],
                        "phase_mode": "angle",
                        "coset": [2, 2],
                    }
                }
            }
        },
    }


def capped_and_plain(head, scale_per_site=SCALE, bound="symmetric"):
    """(capped model, plain model, capped params, plain params): the same network
    with and without the wrapper, sharing every parameter."""
    z2 = {"on": True, "trivial_Z2": True, "symm_modulus": False}
    cap = {"on": True, "bound": bound}
    if scale_per_site is not None:
        cap["scale_per_site"] = scale_per_site
    hilbert = nk.hilbert.Spin(0.5, N)
    capped = Hydra(
        config(head, {"ContrastCap": cap, "Z2": z2}),
        lattice_size=(L, L),
        hilbert=hilbert,
    ).model
    plain = Hydra(config(head, {"Z2": z2}), lattice_size=(L, L), hilbert=hilbert).model
    p_plain = plain.init(jax.random.key(1), jnp.ones((1, N)))
    p_plain = perturbed(p_plain)
    p_capped = {"params": {"NN": {"ContrastCapWrap": p_plain["params"]["NN"]}}}
    return capped, plain, p_capped, p_plain


def perturbed(params, seed=0, scale=0.3):
    """Parameters off the initialisation, so that |c| reaches several s."""
    leaves, tree = jax.tree.flatten(params)
    keys = jax.random.split(jax.random.key(seed), len(leaves))
    return jax.tree.unflatten(
        tree,
        [
            a + scale * jax.random.normal(k, a.shape, a.dtype)
            for a, k in zip(leaves, keys)
        ],
    )


def spins(n=6, seed=0):
    """n configurations with Sz = 0, flat (n, N)."""
    x = np.tile(np.array([1.0, -1.0] * (N // 2)), (n, 1))
    rng = np.random.default_rng(seed)
    for row in x:
        rng.shuffle(row)
    return jnp.asarray(x)


def neel():
    i = np.arange(N)
    return jnp.asarray(((-1.0) ** (i // L + i % L))[None, :])


def translate(x, shift):
    return jnp.roll(x.reshape(-1, L, L), shift, axis=(1, 2)).reshape(-1, N)


def same_log(a, b, tol):
    a, b = np.asarray(a).ravel(), np.asarray(b).ravel()
    return np.allclose(a.real, b.real, atol=tol) and np.allclose(
        np.exp(1j * (a.imag - b.imag)), 1, atol=tol
    )


# ---------------------------------------------------------------------------
# Formula and bound
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bound", ["symmetric", "upper"])
@pytest.mark.parametrize("head", HEAD_STORAGE)
def test_matches_the_formula_on_the_plain_network(head, bound):
    capped, plain, p_capped, p_plain = capped_and_plain(head, bound=bound)
    x = spins()
    log_psi = np.asarray(plain.apply(p_plain, x))
    anchor = np.asarray(plain.apply(p_plain, neel())).real
    c = log_psi.real - anchor
    s = SCALE * N
    expected = (
        s * np.tanh(c / s)
        if bound == "symmetric"
        else np.where(c > 0, s * np.tanh(c / s), c)
    )
    out = np.asarray(capped.apply(p_capped, x))

    assert np.abs(c).max() > s  # the test reaches the nonlinear part
    np.testing.assert_allclose(out.real, expected, atol=1e-12)
    np.testing.assert_allclose(np.exp(1j * (out.imag - log_psi.imag)), 1, atol=1e-12)


@pytest.mark.parametrize("head", HEAD_STORAGE)
def test_contrast_bounded_by_s_and_zero_on_neel(head):
    capped, _, p_capped, _ = capped_and_plain(head)
    p_big = jax.tree.map(lambda a: 3 * a, p_capped)
    x = jnp.concatenate([spins(32, seed=3), neel(), -neel()])
    out = np.asarray(capped.apply(p_big, x)).real

    assert np.all(
        np.abs(out) <= SCALE * N
    )  # strict in exact arithmetic; tanh rounds to 1
    assert (
        np.abs(out).max() > 0.99 * SCALE * N
    )  # the large parameters do reach the bound
    np.testing.assert_allclose(out[-2:], 0, atol=1e-12)  # Neel and its flip (Z2 even)


# ---------------------------------------------------------------------------
# Symmetry: k = 0, Z2 even
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("head", HEAD_STORAGE)
def test_momentum_zero_and_z2_even_preserved(head):
    capped, _, p_capped, _ = capped_and_plain(head)
    x = spins()
    ref = capped.apply(p_capped, x)

    for shift in [(1, 0), (0, 1), (1, 1), (3, 2)]:
        assert same_log(capped.apply(p_capped, translate(x, shift)), ref, tol=1e-9)
    assert same_log(capped.apply(p_capped, -x), ref, tol=1e-9)


# ---------------------------------------------------------------------------
# Gradient, anchor term included
# ---------------------------------------------------------------------------


def directional(f, params, direction):
    return jax.jvp(f, (params,), (direction,))[1]


@pytest.mark.parametrize("head", HEAD_STORAGE)
def test_gradient_matches_finite_differences_with_the_anchor_term(head):
    capped, plain, p_capped, p_plain = capped_and_plain(head)
    x = spins(4)
    s = SCALE * N

    def f(p):
        return capped.apply(p, x)

    direction = perturbed(jax.tree.map(jnp.zeros_like, p_capped), seed=7, scale=1.0)
    h = 1e-6
    plus = jax.tree.map(lambda a, d: a + h * d, p_capped, direction)
    minus = jax.tree.map(lambda a, d: a - h * d, p_capped, direction)
    finite = (np.asarray(f(plus)) - np.asarray(f(minus))) / (2 * h)
    exact = np.asarray(directional(f, p_capped, direction))

    np.testing.assert_allclose(exact, finite, rtol=1e-5, atol=1e-6)

    def frozen_anchor(p):  # the same formula without the derivative of the anchor
        q = {"params": p["params"]["NN"]["ContrastCapWrap"]}
        log_psi = plain.apply({"params": {"NN": q["params"]}}, x)
        anchor = jax.lax.stop_gradient(
            plain.apply({"params": {"NN": q["params"]}}, neel()).real
        )
        return s * jnp.tanh((log_psi.real - anchor) / s) + 1j * log_psi.imag

    without_anchor = np.asarray(directional(frozen_anchor, p_capped, direction))
    assert np.abs(without_anchor.real - exact.real).max() > 1e3 * 1e-6


# ---------------------------------------------------------------------------
# float32 network
# ---------------------------------------------------------------------------


@pytest.fixture
def restore_float64():
    yield
    precision.set_network_dtype("float64")


@pytest.mark.parametrize("head", HEAD_STORAGE)
def test_float32_network_close_to_float64_and_bounded(head, restore_float64):
    capped, _, p_capped, _ = capped_and_plain(head)
    x = spins()
    ref = np.asarray(capped.apply(p_capped, x))

    precision.set_network_dtype("float32")
    kw = precision.state_kwargs(capped)
    low = np.asarray(kw["apply_fun"](p_capped, x))

    assert np.all(np.isfinite(low)) and np.all(np.abs(low.real) <= SCALE * N)
    assert same_log(low, ref, tol=1e-4)


# ---------------------------------------------------------------------------
# Construction and validation
# ---------------------------------------------------------------------------


def test_registered_as_symmetry_wrapper():
    assert REGISTRY_SYMM["ContrastCap"] is ContrastCap
    assert symm_submodule_dict["ContrastCap"] == "ContrastCapWrap"


def test_must_be_the_outermost_wrapper():
    z2 = {"on": True, "trivial_Z2": True, "symm_modulus": False}
    cap = {"on": True, "scale_per_site": SCALE, "bound": "symmetric"}
    with pytest.raises(ValueError, match="first entry"):
        Hydra(
            config("OutputHead", {"Z2": z2, "ContrastCap": cap}),
            lattice_size=(L, L),
            hilbert=nk.hilbert.Spin(0.5, N),
        )


def test_off_wrapper_may_stay_anywhere():
    z2 = {"on": True, "trivial_Z2": True, "symm_modulus": False}
    cap = {"on": False, "scale_per_site": SCALE, "bound": "symmetric"}
    model = Hydra(
        config("OutputHead", {"Z2": z2, "ContrastCap": cap}),
        lattice_size=(L, L),
        hilbert=nk.hilbert.Spin(0.5, N),
    ).model
    assert (
        "ContrastCapWrap"
        not in model.init(jax.random.key(0), jnp.ones((1, N)))["params"]["NN"]
    )


def test_unknown_bound_raises():
    with pytest.raises(ValueError, match="expected one of"):
        capped, _, p_capped, _ = capped_and_plain("OutputHead", bound="lower")
        capped.apply(p_capped, spins(2))


@pytest.mark.parametrize("shape", [(3, 3), (4, 3)])
def test_odd_side_raises(shape):
    with pytest.raises(ValueError, match="both sides even"):
        ContrastCap(ContrastCapWrap=lambda y: y).init(
            jax.random.key(0), jnp.ones((1, *shape, 1))
        )


def test_default_scale_per_site_is_0_45():
    """s = 0.45 N when the config does not give it (0.4 cannot hold the 6x6 tails)."""
    capped, plain, p_capped, p_plain = capped_and_plain(
        "OutputHead", scale_per_site=None
    )
    x = spins()
    c = (
        np.asarray(plain.apply(p_plain, x)).real
        - np.asarray(plain.apply(p_plain, neel())).real
    )
    s = 0.45 * N

    np.testing.assert_allclose(
        np.asarray(capped.apply(p_capped, x)).real, s * np.tanh(c / s), atol=1e-12
    )


@pytest.mark.parametrize("head", HEAD_STORAGE)
def test_forward_mode_jvp_works_and_matches_reverse_mode(head):
    """jax.jvp (trust region of the SR driver) through the anchor rule."""
    capped, _, p_capped, _ = capped_and_plain(head)
    x = spins(3)
    direction = perturbed(jax.tree.map(jnp.zeros_like, p_capped), seed=5, scale=1.0)

    forward = jax.jvp(lambda p: capped.apply(p, x), (p_capped,), (direction,))[1]
    _, pullback = jax.vjp(lambda p: capped.apply(p, x).real, p_capped)
    rows = [pullback(jnp.eye(3)[i])[0] for i in range(3)]
    reverse = [
        sum(
            jnp.vdot(a, b)
            for a, b in zip(jax.tree.leaves(r), jax.tree.leaves(direction))
        )
        for r in rows
    ]

    np.testing.assert_allclose(np.asarray(forward).real.ravel(), reverse, rtol=1e-9)
