"""
Little groups of the C4v wrapper's operations (Hydra/little_groups.py): the
catalogs of 4x4, 6x6 and 8x8, the names and signs of NNs, the rows of E, the
origin of the wrapper and a projective case.

Run (CPU is enough):
    JAX_PLATFORMS=cpu .venv/bin/python -m pytest pytests/test_irreps -q
"""

import itertools
import os
import sys

import jax
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
sys.path.append(ROOT)
from Hydra.little_groups import (
    POINT_OPERATION_NAMES,
    LittleGroupError,
    PointOperation,
    ProjectiveRepresentationError,
    irrep_catalog,
    little_group,
    little_group_operations,
    wrapper_point_operations,
)
from Hydra.NN.NN.Symm.C4v import C4V_IRREPS, c4v_characters

C2V = ("E", "C2", "sigma_y", "sigma_x")
# Little group of one momentum (q_y, q_x) per star
EXPECTED = {
    4: {
        (0, 0): POINT_OPERATION_NAMES,
        (1, 0): ("E", "sigma_x"),
        (1, 1): ("E", "sigma_d"),
        (2, 0): C2V,
        (2, 1): ("E", "sigma_y"),
        (2, 2): POINT_OPERATION_NAMES,
    },
    6: {
        (0, 0): POINT_OPERATION_NAMES,
        (1, 0): ("E", "sigma_x"),
        (1, 1): ("E", "sigma_d"),
        (2, 0): ("E", "sigma_x"),
        (2, 1): ("E",),
        (2, 2): ("E", "sigma_d"),
        (3, 0): C2V,
        (3, 1): ("E", "sigma_y"),
        (3, 2): ("E", "sigma_y"),
        (3, 3): POINT_OPERATION_NAMES,
    },
}
IRREP_NAMES = {
    "C4v": ["A1", "A2", "B1", "B2", "E"],
    "C2v": ["A1", "A2", "B1", "B2"],
    "Cs": ["A'", "A''"],
    "C1": ["A"],
}


@pytest.mark.parametrize("L", [4, 6])
def test_catalog_little_groups_and_irreps(L):
    """Gamma and M: C4v, 5 irreps; X: C2v, 4; lines: one mirror; general position: C1."""
    catalog = irrep_catalog((L, L))
    found = {lg.momentum: lg.operation_names for lg in catalog.little_groups}
    assert found == EXPECTED[L]
    for lg in catalog.little_groups:
        assert [irrep.name for irrep in lg.irreps] == IRREP_NAMES[lg.name]
        assert sum(irrep.dimension**2 for irrep in lg.irreps) == len(lg.operations)
        assert len(lg.star) * len(lg.operations) == 8
    assert sum(len(lg.star) for lg in catalog.little_groups) == L * L


def test_8x8_catalog_matches_the_reference_notebook():
    """Reference values: the 8x8 catalog of layer_group_symmetrization.ipynb,
    30 (k, z) pairs and 74 derived ansatze (one per row of every irrep), on 15
    stars of sizes 1, 2, 4 and 8."""
    catalog = irrep_catalog((8, 8))
    assert (catalog.n_sectors, catalog.n_projectors) == (30, 74)
    assert sorted(len(lg.star) for lg in catalog.little_groups) == sorted(
        [1, 4, 4, 4, 2, 4, 8, 8, 4, 4, 8, 4, 4, 4, 1]
    )


@pytest.mark.parametrize("L", [4, 5, 6])
def test_permutation_test_is_the_stabilizer_of_q(L):
    """g T g^-1 against the characters (permutations) == g q = q mod L (linear parts)."""
    operations = wrapper_point_operations((L, L))
    for q in itertools.product(range(L), repeat=2):
        kept = [op.name for op in little_group_operations((L, L), q)]
        expected = [
            op.name
            for op in operations
            if np.array_equal(op.matrix @ q % L, np.array(q))
        ]
        assert kept == expected, q


def test_operation_names_describe_their_action():
    """(g s)[y, x] = s[...]: the gather of each name, on an odd lattice."""
    L = 5
    grid = np.arange(L * L).reshape(L, L)
    images = {
        "E": grid,
        "C4": np.rot90(grid),
        "C2": grid[::-1, ::-1],
        "C4^3": np.rot90(grid, 3),
        "sigma_d": grid.T,
        "sigma_y": grid[::-1, :],
        "sigma_d'": grid[::-1, ::-1].T,
        "sigma_x": grid[:, ::-1],
    }
    for op in wrapper_point_operations((L, L)):
        np.testing.assert_array_equal(op.permutation, images[op.name].reshape(-1))


@pytest.mark.parametrize("name", sorted(C4V_IRREPS))
def test_c4v_names_and_signs_are_those_of_the_wrapper(name):
    for L in (4, 6):
        for q in ((0, 0), (L // 2, L // 2)):
            irrep = little_group((L, L), q).irrep(name)
            chi = np.asarray(c4v_characters(name))
            np.testing.assert_allclose(irrep.characters, chi, atol=1e-12)
            np.testing.assert_allclose(8 * irrep.weights(0), chi, atol=1e-12)


@pytest.mark.parametrize("L", [4, 6])
def test_irreps_are_unitary_representations(L):
    """D(g) D(h) = D(g h) with g h the composed permutations; orthonormal characters."""
    for q in itertools.product(range(L), repeat=2):
        lg = little_group((L, L), q)
        ops = lg.operations
        index = {op.permutation.tobytes(): i for i, op in enumerate(ops)}
        for irrep in lg.irreps:
            D = irrep.matrices
            eye = np.broadcast_to(np.eye(irrep.dimension), D.shape)
            np.testing.assert_allclose(
                np.einsum("gij,gkj->gik", D, D.conj()), eye, atol=1e-12
            )
            for (a, g), (b, h) in itertools.product(enumerate(ops), repeat=2):
                product = index[h.permutation[g.permutation].tobytes()]  # h first
                np.testing.assert_allclose(D[a] @ D[b], D[product], atol=1e-12)
        chi = np.array([irrep.characters for irrep in lg.irreps])
        np.testing.assert_allclose(
            chi @ chi.conj().T / len(ops), np.eye(len(chi)), atol=1e-12
        )


@pytest.mark.parametrize("q", [(0, 0), (2, 2)])
def test_rows_of_e_are_the_sigma_x_partners(q):
    lg = little_group((4, 4), q)
    E = lg.irrep("E")
    sigma_x = lg.operation_names.index("sigma_x")
    np.testing.assert_allclose(E.matrices[sigma_x], np.diag([1.0, -1.0]), atol=1e-12)
    # the two rows add up to the projector onto E: weights 2/8 chi(g)
    np.testing.assert_allclose(
        E.weights(0) + E.weights(1), 2 / 8 * np.array(E.characters), atol=1e-12
    )


def test_names_follow_the_origin_of_the_wrapper():
    """A plaquette for even L: at M every name differs from the one with the
    origin on a site, at Gamma none does (the ED of the sector states pins it,
    test_sector_ed.py)."""
    m = little_group((4, 4), (2, 2))
    assert {irrep.name: irrep.site_name for irrep in m.irreps} == {
        "A1": "B2",
        "A2": "B1",
        "B1": "A2",
        "B2": "A1",
        "E": "E",
    }
    for lg in (little_group((4, 4), (0, 0)), little_group((5, 5), (1, 1))):
        assert all(irrep.name == irrep.site_name for irrep in lg.irreps)


def site_operation(op, L):
    """The same linear part about site (0, 0): the content of r moves to R r."""
    sites = np.stack(np.unravel_index(np.arange(L * L), (L, L)), axis=-1)
    destination = np.ravel_multi_index(((sites @ op.matrix.T) % L).T, (L, L))
    return PointOperation(
        name=op.name,
        permutation=np.argsort(destination),
        matrix=op.matrix,
        shift=(0, 0),
    )


def test_operations_about_two_origins_are_refused_as_projective():
    """Rotations about a site with mirrors about a plaquette compose only up
    to translations; at M those have character -1."""
    L = 4
    mixed = tuple(
        site_operation(op, L) if op.name in ("C4", "C2", "C4^3") else op
        for op in wrapper_point_operations((L, L))
    )
    with pytest.raises(ProjectiveRepresentationError):
        little_group((L, L), (2, 2), operations=mixed)
    assert little_group((L, L), (0, 0), operations=mixed).name == "C4v"


@pytest.mark.parametrize(
    "size, q", [((4, 6), (0, 0)), ((2, 2), (0, 0)), ((4, 4), (4, 0))]
)
def test_bad_lattice_or_momentum(size, q):
    with pytest.raises(LittleGroupError):
        little_group(size, q)
