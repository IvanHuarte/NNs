import os
import sys

import jax
import jax.numpy as jnp

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))
from Hydra.NN.NN.SingleModules.CvT3 import ConvProjectionBlock, CvT3, StageBlock
from pytests.test_equivariance._trasl_equiv_check import traslation_equivariant

key = jax.random.PRNGKey(0)
lattice_size = (8, 8)
C_in = 4
C_out = 8
atol = 1e-10
verbosity = 0


def check(model, channels_in):
    x0 = jax.random.choice(
        key, jnp.array([-1.0, 1.0]), shape=(1, *lattice_size, channels_in)
    )
    params = model.init(key, x0)
    assert traslation_equivariant(x0, params, model, atol=atol, v=verbosity)


def test_ConvProjectionBlock():
    check(ConvProjectionBlock(channels=C_in, n_heads=4), C_in)


def test_StageBlock():
    check(StageBlock(n_CP_blocks=1, channels=C_out, n_heads=4, kernel=(3, 3)), C_in)


def test_StageBlock_strided():
    model = StageBlock(
        n_CP_blocks=1, channels=C_out, n_heads=4, kernel=(3, 3), strides=(2, 2)
    )
    check(model, C_in)


def test_CvT3():
    model = CvT3(
        n_CP_blocks=(1, 1),
        channels=(2 * C_out, C_out),
        attn_heads=(4, 4),
        kernel=((3, 3), (3, 3)),
        strides=((2, 2), (1, 1)),
        final_architecture=None,
    )
    check(model, 1)


# ------------------------------------------------------------------
# Transformer-block options (activation / ffn / norm / W_O)
# ------------------------------------------------------------------
import pytest

OPTIONS = [
    dict(ffn_act="gelu"),
    dict(ffn_factor=4),
    dict(ffn_out="linear"),
    dict(norm="pre"),
    dict(norm="post"),
    dict(attn_out_proj=True),
    dict(
        norm="pre", ffn_out="linear", ffn_act="gelu", ffn_factor=4, attn_out_proj=True
    ),
]


@pytest.mark.parametrize("opts", OPTIONS)
def test_CvT3_options_equivariant(opts):
    model = CvT3(
        n_CP_blocks=(1, 1),
        channels=(C_in, C_out),
        attn_heads=(2, 2),
        kernel=((3, 3), (3, 3)),
        strides=((1, 1), (1, 1)),
        **opts,
    )
    x0 = jax.random.choice(key, jnp.array([-1.0, 1.0]), shape=(1, *lattice_size, 1))
    params = model.init(key, x0)
    assert traslation_equivariant(x0, params, model, atol=atol, v=verbosity)


def test_CvT3_bad_options():
    x0 = jnp.ones((1, *lattice_size, 1))
    for opts in (dict(norm="xx"), dict(ffn_out="xx"), dict(attn_bias="xx")):
        model = CvT3(
            n_CP_blocks=(1,),
            channels=(C_in,),
            attn_heads=(2,),
            kernel=((3, 3),),
            strides=((1, 1),),
            **opts,
        )
        with pytest.raises(ValueError):
            model.init(key, x0)


# ------------------------------------------------------------------
# Relative positional bias of the attention (attn_bias="relative")
# ------------------------------------------------------------------
import flax
import numpy as np

from Hydra.NN.NN.SingleModules.CvT3 import relative_position_bias

BIAS_TABLE = "rel_pos_bias"  # parameter name of the table of each block


def strided_cvt3(attn_bias):
    """Stride 2 then 1, as the production CvT3: 8x8 spins -> 4x4 tokens."""
    return CvT3(
        n_CP_blocks=(1, 2),
        channels=(C_in, C_out),
        attn_heads=(2, 4),
        kernel=((3, 3), (3, 3)),
        strides=((2, 2), (1, 1)),
        attn_bias=attn_bias,
    )


def spins(batch=2):
    return jax.random.choice(
        key, jnp.array([-1.0, 1.0]), shape=(batch, *lattice_size, 1)
    )


def bias_tables(params):
    flat = flax.traverse_util.flatten_dict(params)
    return {path: v for path, v in flat.items() if path[-1] == BIAS_TABLE}


def with_random_tables(params, seed=1):
    """The same parameters with every bias table drawn from N(0, 1)."""
    flat = flax.traverse_util.flatten_dict(params)
    tables = bias_tables(params)
    keys = jax.random.split(jax.random.PRNGKey(seed), len(tables))
    for k, (path, table) in zip(keys, tables.items()):
        flat[path] = jax.random.normal(k, table.shape, table.dtype)
    return flax.traverse_util.unflatten_dict(flat)


def test_relative_bias_one_zero_table_per_block_on_the_token_grid():
    tables = bias_tables(strided_cvt3("relative").init(key, spins()))
    tokens = (lattice_size[0] // 2, lattice_size[1] // 2)
    shapes = sorted(v.shape for v in tables.values())
    assert shapes == [(2, *tokens), (4, *tokens), (4, *tokens)]  # 1 + 2 blocks
    assert not any(jnp.any(v) for v in tables.values())


def test_relative_bias_starts_as_the_original_network():
    """Same key: the weights of attn_bias="none" plus zero tables, same output."""
    x = spins()
    params = strided_cvt3("relative").init(key, x)
    reference = strided_cvt3("none").init(key, x)
    weights = {
        path: v
        for path, v in flax.traverse_util.flatten_dict(params).items()
        if path[-1] != BIAS_TABLE
    }
    flat_reference = flax.traverse_util.flatten_dict(reference)
    assert weights.keys() == flat_reference.keys()
    assert all(jnp.array_equal(weights[p], v) for p, v in flat_reference.items())
    y_none = strided_cvt3("none").apply(reference, x)
    assert jnp.array_equal(strided_cvt3("relative").apply(params, x), y_none)


def test_relative_bias_enters_the_scores():
    x = spins()
    model = strided_cvt3("relative")
    params = model.init(key, x)
    y_random = model.apply(with_random_tables(params), x)
    assert not jnp.allclose(model.apply(params, x), y_random)


@pytest.mark.parametrize(
    "strides", [((1, 1), (1, 1)), ((2, 2), (1, 1))], ids=["stride1", "stride2"]
)
def test_relative_bias_keeps_translation_equivariance(strides):
    """Nonzero tables: a bias that depended on absolute positions would fail."""
    model = CvT3(
        n_CP_blocks=(1, 1),
        channels=(C_in, C_out),
        attn_heads=(2, 2),
        kernel=((3, 3), (3, 3)),
        strides=strides,
        attn_bias="relative",
    )
    x0 = spins(batch=1)
    params = with_random_tables(model.init(key, x0))
    assert traslation_equivariant(x0, params, model, atol=atol, v=verbosity)


def test_relative_position_bias_is_indexed_by_the_periodic_displacement():
    heads, H, W = 2, 3, 4  # H != W: swapped rows and columns would fail
    table = jax.random.normal(key, (heads, H, W))
    sites = list(np.ndindex(H, W))  # row-major, the token order of the block
    expected = np.empty((heads, H * W, H * W))
    for i, (y_i, x_i) in enumerate(sites):
        for j, (y_j, x_j) in enumerate(sites):
            expected[:, i, j] = table[:, (y_i - y_j) % H, (x_i - x_j) % W]
    np.testing.assert_array_equal(relative_position_bias(table), expected)
