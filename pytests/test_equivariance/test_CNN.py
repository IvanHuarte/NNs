"""
CNN (blocks Conv -> LayerNorm -> swish with circular padding) as a backbone.

With final_architecture=None the CNN returns its grid (B, H', W', C), with
H' = L0 / (product of strides and pooling strides), as ViT2D and CvT3 do, so
it serves under Sequivariant. The heads that pool tokens flatten it first.
The tests pin:

1. OutputHead, DeepOutputHead, ComplexHead, BoundedOutputHead and
   CappedOutputHead after the CNN give bit for bit the log psi, with the same
   parameter names, of the CNN that returned the flattened tokens (B, N', C)
   (_cnn_frozen.py), SzaboOutput included (it flattens the grid);
2. the final_architecture tuple branch ([] included) is unchanged;
3. under Sequivariant on 6x6 the CNN gives exact momentum eigenstates with
   OutputHead (OH), BoundedOutputHead (BOH) and CappedOutputHead (COH).

Run (CPU is enough):
    JAX_PLATFORMS=cpu .venv/bin/python -m pytest pytests/test_equivariance/test_CNN.py -q
"""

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
from Hydra.NN.NeuralNetwork import NeuralNetwork
from Hydra.NN.NN.FluxModules.Sequential import Sequential
from Hydra.NN.NN.FluxModules.Sequivariant import Sequivariant
from Hydra.NN.NN.SingleModules.CNN import CNN
from Hydra.NN.NN.SingleModules.FluxFunc import (
    BoundedOutputHead,
    CappedOutputHead,
    ComplexHead,
    DeepOutputHead,
    OutputHead,
    SzaboOutput,
)
from Hydra.NN.utils import setup_from_template
from pytests.test_equivariance import _cnn_frozen as frozen
from pytests.test_equivariance._trasl_equiv_check import traslation_equivariant_irrep

L = 6
D_MODEL = 8
CHANNELS = (6, 6)
CNN_CASES = {  # CNN options and the coset that makes Sequivariant exact
    "stride1": ({"strides": ((1, 1), (1, 1))}, None),
    "stride2": ({"strides": ((2, 2), (1, 1))}, (2, 2)),
    # one block: the pooling window is the kernel (3x3) in every block, so a
    # second pooled block on the 3x3 grid would average it to a constant
    "pool2": (
        {
            "channels": CHANNELS[:1],
            "strides": ((1, 1),),
            "use_pooling": True,
            "pooling_strides": ((2, 2),),
        },
        (2, 2),
    ),
}
HEADS = {
    "OH": lambda: OutputHead(d_model=D_MODEL),
    "DOH": lambda: DeepOutputHead(
        d_model=(D_MODEL, D_MODEL),
        activations_real=(None, None),
        activations_imag=(None, None),
    ),
    "CH": lambda: ComplexHead(d_model=D_MODEL),
    "BOH": lambda: BoundedOutputHead(d_model=D_MODEL, lattice_size=(L, L)),
    "COH": lambda: CappedOutputHead(d_model=D_MODEL, lattice_size=(L, L)),
}
SYMMETRY_HEADS = ("OH", "BOH", "COH")
PSI_ZERO = np.finfo(np.float64).min  # Sequivariant's log psi where |z| < eps


def make_cnn(module, case, **kw):
    options, _ = CNN_CASES[case]
    return module(lattice_size=(L, L), **({"channels": CHANNELS} | options), **kw)


def spins(n=4, seed=0):
    """n configurations of the L x L lattice with Sz = 0, (n, L, L, 1)."""
    x = np.tile(np.array([1.0, -1.0] * (L * L // 2)), (n, 1))
    rng = np.random.default_rng(seed)
    for row in x:
        rng.shuffle(row)
    return jnp.asarray(x.reshape(n, L, L, 1))


def perturbed(params, seed=0, scale=0.5):
    """Parameters off the initialisation (biases != 0, LayerNorm scale != 1)."""
    rng = np.random.default_rng(seed)
    return jax.tree.map(lambda a: a + scale * rng.standard_normal(a.shape), params)


def assert_same_params(a, b):
    """Same parameter names, shapes and values."""
    assert jax.tree_util.tree_structure(a) == jax.tree_util.tree_structure(b)
    for leaf_a, leaf_b in zip(
        jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)
    ):
        np.testing.assert_array_equal(leaf_a, leaf_b)


def assert_same_as_frozen(new, old):
    """Same initial parameters and bit for bit the same output (atol 0)."""
    x = spins()
    params = new.init(jax.random.key(0), x)
    assert_same_params(params, old.init(jax.random.key(0), x))
    params = perturbed(params)
    np.testing.assert_array_equal(new.apply(params, x), old.apply(params, x))


# ---------------------------------------------------------------------------
# The heads see the same tokens as with the flattened CNN
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("head", HEADS)
@pytest.mark.parametrize("case", CNN_CASES)
def test_head_after_cnn_bit_identical_to_flattened_cnn(case, head):
    new = Sequential(Seq=(make_cnn(CNN, case), HEADS[head]()))
    old = Sequential(Seq=(make_cnn(frozen.CNN, case), HEADS[head]()))
    assert_same_as_frozen(new, old)


def test_szabo_output_after_cnn_bit_identical_to_flattened_cnn():
    new = Sequential(Seq=(make_cnn(CNN, "stride1"), SzaboOutput(lattice_size=(L, L))))
    old = Sequential(
        Seq=(make_cnn(frozen.CNN, "stride1"), SzaboOutput(lattice_size=(L, L)))
    )
    assert_same_as_frozen(new, old)


@pytest.mark.parametrize("final_architecture", [(), (1,), (4, 1)])
def test_final_architecture_tuple_branch_unchanged(final_architecture):
    """Sum over the sites, then the Dense chain: (B, C) with () as before."""
    new = make_cnn(CNN, "stride2", final_architecture=final_architecture)
    old = make_cnn(frozen.CNN, "stride2", final_architecture=final_architecture)
    assert_same_as_frozen(new, old)


@pytest.mark.parametrize(
    "case, grid", [("stride1", (6, 6)), ("stride2", (3, 3)), ("pool2", (3, 3))]
)
def test_returns_the_grid_without_final_architecture(case, grid):
    model = make_cnn(CNN, case)
    x = spins()
    out = model.apply(model.init(jax.random.key(0), x), x)
    assert out.shape == (x.shape[0], *grid, CHANNELS[-1])


# ---------------------------------------------------------------------------
# Momentum eigenstates under Sequivariant (6x6)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("irrep", [(0, 0), (1, 2)])
@pytest.mark.parametrize("head", SYMMETRY_HEADS)
@pytest.mark.parametrize("case", CNN_CASES)
def test_momentum_eigenstate_under_sequivariant(case, head, irrep):
    """log psi(T_r x) = log psi(x) + i k.r for the 36 translations of the 6x6 lattice."""
    _, coset = CNN_CASES[case]
    model = Sequivariant(
        SeqV=(make_cnn(CNN, case), HEADS[head]()), irrep=irrep, coset=coset
    )
    x = spins()
    params = perturbed(model.init(jax.random.key(0), x))
    compiled = SimpleNamespace(apply=jax.jit(model.apply))  # 37 calls, one trace
    # psi = 0 (log psi = finfo.min where |z| < eps) would make the check empty
    assert np.all(np.asarray(compiled.apply(params, x).real) > PSI_ZERO / 2)

    # float64 rounding of log psi ~ 1e-14; a broken symmetry moves it by ~1e-2
    assert traslation_equivariant_irrep(x, params, compiled, irrep, atol=1e-9)


@pytest.mark.parametrize(
    "head", ["OutputHead", "BoundedOutputHead", "CappedOutputHead"]
)
def test_built_from_a_template_with_final_architecture_null(head):
    """{"Sequivariant": {"CNN": {}, head: {}, ...}} with the storage of config3."""
    storage = {
        "CNN": {
            "channels": list(CHANNELS),
            "strides": [[2, 2], [1, 1]],
            "kernel": [3, 3],
            "use_pooling": False,
            "pooling_strides": [[1, 1], [1, 1]],
            "final_architecture": None,
        },
        head: {"d_model": D_MODEL},
    }
    template = {"Sequivariant": {"CNN": {}, head: {}, "irrep": [1, 2], "coset": [2, 2]}}
    model = NeuralNetwork(
        setup_from_template(template, storage, {}),
        lattice_size=(L, L),
        hilbert=nk.hilbert.Spin(0.5, L * L),
    ).model
    x = spins()
    params = perturbed(model.init(jax.random.key(0), x))
    compiled = SimpleNamespace(apply=jax.jit(model.apply))
    out = compiled.apply(params, x)

    assert out.shape == (x.shape[0],) and np.all(np.isfinite(np.asarray(out)))
    assert traslation_equivariant_irrep(x, params, compiled, (1, 2), atol=1e-9)
