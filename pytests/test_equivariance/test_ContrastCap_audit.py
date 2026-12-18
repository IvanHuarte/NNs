"""
ContrastCap outside k = 0 / Z2 even and outside square lattices: sectors, rectangular
lattices and warm starts from a network without the wrapper.

Run (CPU is enough):
    JAX_PLATFORMS=cpu .venv/bin/python -m pytest pytests/test_equivariance/test_ContrastCap_audit.py -q
"""

import copy
import os
import sys

import jax
import jax.numpy as jnp
import netket as nk
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))
from Hydra.NN.Hydra import Hydra
from Hydra.NN.utils import flatten_with_paths

S = 0.05  # scale_per_site: small, so that the cap acts on random configurations


def config(irrep, z2_even, bound="upper", cap_on=True, stages=None):
    storage = {
        "ViT2D": {
            "token_size": [2, 2],
            "embedding_d": 8,
            "n_heads": 2,
            "n_blocks": 1,
            "n_ffn_layers": 1,
            "final_architecture": None,
        },
        "OutputHead": {"d_model": 6, "only_phase": False},
    }
    template = {
        "Sequivariant": {
            "ViT2D": {},
            "OutputHead": {},
            "irrep": list(irrep),
            "phase_mode": "angle",
            "coset": [2, 2],
        }
    }
    return {
        "print_arch": False,
        "load_model": {"parameters": False, "sampler": False},
        "storage": storage,
        "symm_wrapper": {
            "ContrastCap": {"on": cap_on, "scale_per_site": S, "bound": bound},
            "Z2": {"on": True, "trivial_Z2": z2_even, "symm_modulus": False},
        },
        "selection": "T",
        "T": stages or {"stage0": {"template": template}},
    }


def build(cfg, shape):
    n = shape[0] * shape[1]
    return Hydra(
        copy.deepcopy(cfg), lattice_size=shape, hilbert=nk.hilbert.Spin(0.5, n)
    )


def perturbed(params, seed=0, scale=0.3):
    rng = np.random.default_rng(seed)
    return jax.tree.map(lambda a: a + scale * rng.standard_normal(a.shape), params)


def spins(shape, n=6, seed=0):
    size = shape[0] * shape[1]
    x = np.tile(np.array([1.0, -1.0] * (size // 2)), (n, 1))
    rng = np.random.default_rng(seed)
    for row in x:
        rng.shuffle(row)
    return jnp.asarray(x)


def neel(shape):
    y, x = np.meshgrid(*(np.arange(n) for n in shape), indexing="ij")
    return jnp.asarray(np.where((y + x) % 2 == 0, 1.0, -1.0).reshape(1, -1))


def test_upper_keeps_momentum_pi_pi_and_z2_odd():
    """k = (pi, pi), Z2 odd: psi(Neel) != 0, "upper" is exact there (docstring)."""
    shape = (4, 4)
    model = build(config((2, 2), z2_even=False), shape).model
    x = spins(shape)
    p = perturbed(model.init(jax.random.key(0), x))
    f = jax.jit(model.apply)
    ref = f(p, x)
    assert np.all(np.asarray(ref.real) > -1e300)  # no configuration forbidden here

    shifted = jnp.roll(x.reshape(-1, *shape), 1, axis=1).reshape(x.shape)
    for y, factor in ((shifted, -1.0), (-x, -1.0)):  # e^{i pi}, Z2 odd
        np.testing.assert_allclose(np.exp(f(p, y) - ref), factor, atol=1e-9)


def test_neel_anchor_on_a_rectangular_lattice():
    """4x6: c(Neel) = 0, so log|psi_capped(Neel)| = 0 whatever the network."""
    shape = (4, 6)
    model = build(config((0, 0), z2_even=True, bound="symmetric"), shape).model
    p = perturbed(model.init(jax.random.key(0), spins(shape)))

    out = model.apply(p, neel(shape))

    np.testing.assert_allclose(out.real, 0.0, atol=1e-12)


def test_warm_start_from_a_network_without_contrastcap():
    """Stage 0 plain (ContrastCap off), stage 1 on with load A -> A: every array
    lands in the same place (ContrastCapWrap is skipped like Z2Wrap)."""
    shape = (4, 4)
    stage0 = config((0, 0), z2_even=True)["T"]["stage0"]
    stages = {
        "stage0": {**stage0, "save_params": True},
        "stage1": {
            "template": {"stage0": {}},
            "symm_wrapper": {"ContrastCap": {"on": True}},
            "load": [["stage0", "A", "A"]],
        },
    }
    hydra = build(config((0, 0), True, "symmetric", cap_on=False, stages=stages), shape)
    x = spins(shape)
    p0 = perturbed(hydra.model.init(jax.random.key(0), x))
    plain = hydra.model.apply(p0, x)
    plain_neel = hydra.model.apply(p0, neel(shape))
    hydra.arch_evol(p0)
    p1 = hydra.weight_transplantation(hydra.model.init(jax.random.key(7), x))

    leaves1 = {
        tuple(k for k in path if k != "ContrastCapWrap"): a
        for path, a in flatten_with_paths(p1)
    }
    assert all(jnp.array_equal(a, leaves1[path]) for path, a in flatten_with_paths(p0))
    s = S * 16
    expected = s * jnp.tanh((plain.real - plain_neel.real) / s) + 1j * plain.imag
    np.testing.assert_allclose(hydra.model.apply(p1, x), expected, atol=1e-10)


@pytest.mark.parametrize("bound", ["symmetric", "upper"])
def test_sector_where_neel_amplitude_vanishes_raises(bound):
    with pytest.raises(ValueError):
        build(config((2, 0), z2_even=True, bound=bound), (4, 4))


def test_symmetric_bound_outside_k0_z2_even_raises():
    with pytest.raises(ValueError):
        build(config((2, 2), z2_even=False, bound="symmetric"), (4, 4))
