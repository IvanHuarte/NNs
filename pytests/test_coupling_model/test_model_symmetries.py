"""
Symmetries of H declared by every coupling model (CouplingModel.is_symmetric_under,
is_spin_flip_symmetric) against the exact check on the whole basis
(Hydra/exact_diagonalization.commuting_operations), on lattices of at most 4x4:
boundaries, site orders, fields and anisotropic couplings.

Run (CPU is enough):
    JAX_PLATFORMS=cpu .venv/bin/python -m pytest pytests/test_coupling_model -q
"""

import os
import sys

import jax
import netket as nk
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
sys.path.append(ROOT)
from CouplingModel import REGISTRED_MODELS
from Hydra.exact_diagonalization import commuting_operations
from Hydra.little_groups import translation_permutation, wrapper_point_operations

PERIODIC = {"bc": "periodic", "order": "default_2"}
OPEN = {"bc": "open", "order": "default_2"}
J1J2 = {"J1": 1.0, "J2": 0.5}
CASES = [
    ("J1J2Square", (4, 4), J1J2, PERIODIC),
    ("J1J2Square", (4, 4), J1J2, OPEN),
    ("J1J2Square", (4, 4), J1J2, {"bc": "periodic", "order": "default_1"}),
    ("J1J2Square", (4, 4), J1J2, {"bc": "periodic", "order": "snake_2"}),
    ("J1J2Square", (4, 4), {**J1J2, "fields": [0.3, 0.0, 0.0]}, PERIODIC),
    ("J1J2Square", (4, 4), {**J1J2, "fields": [0.0, 0.3, 0.0]}, PERIODIC),
    ("J1J2Square", (4, 4), {**J1J2, "fields": [0.0, 0.0, 0.3]}, PERIODIC),
    ("J1J2Square", (3, 3), J1J2, PERIODIC),
    ("J1J2Square", (2, 4), J1J2, PERIODIC),
    ("IsingSquare", (4, 4), {"J": 1.0, "fields": [0.5]}, PERIODIC),
    ("IsingSquare", (4, 4), {"J": 1.0, "fields": [0.5]}, OPEN),
    (
        "IsingSquare",
        (4, 4),
        {"J": 1.0, "fields": [0.5], "ops": [["Z"], ["ZZ"]]},
        PERIODIC,
    ),
    (
        "IsingSquare",
        (4, 4),
        {"J": 1.0, "fields": [0.5], "ops": [["X"], ["XZ"]]},
        PERIODIC,
    ),
    ("SSMSquare", (4, 4), {"J": 1.0, "Jp": 0.6, "fields": [0.0, 0.0, 0.0]}, PERIODIC),
    ("LRSquare", (4, 4), {"J": 1.0, "alpha": 2.0, "fields": [0.0, 0.0]}, PERIODIC),
    ("LRSquare", (4, 4), {"J": 1.0, "alpha": 2.0, "fields": [0.0, 0.0]}, OPEN),
    ("LRSquare", (4, 4), {"J": 1.0, "alpha": 2.0, "fields": [0.0, 0.5]}, PERIODIC),
    (
        "LRSquare",
        (4, 4),
        {"J": 1.0, "alpha": 3.0, "fields": [0.4, 0.0], "ops": [["X", "Z"], ["ZZ"]]},
        PERIODIC,
    ),
    ("Oxalate", (4, 4), {"couplings": [1.0, 30.0, 60.0]}, PERIODIC),
    ("Oxalate", (4, 4), {"couplings": [1.0, 90.0, 60.0]}, PERIODIC),
    ("Oxalate", (4, 4), {"couplings": [1.0, 90.0, 0.0]}, PERIODIC),
    ("Oxalate", (4, 4), {"couplings": [1.0, 90.0, 0.0]}, OPEN),
]


def permutations(size):
    found = {
        "Ty": translation_permutation(size, (1, 0)),
        "Tx": translation_permutation(size, (0, 1)),
    }
    if size[0] == size[1]:
        found.update({op.name: op.permutation for op in wrapper_point_operations(size)})
    return found


@pytest.mark.parametrize("name, size, params, lattice", CASES)
def test_declared_symmetries_are_the_exact_ones(name, size, params, lattice):
    model = REGISTRED_MODELS[name](size, **params, **lattice).cm
    hilbert = nk.hilbert.Spin(0.5, N=int(np.prod(size)))  # no Sz constraint
    hamiltonian = model.build_hamiltonian(hilbert)
    exact = commuting_operations(hilbert, hamiltonian, permutations(size))
    declared = {
        operation: model.is_symmetric_under(permutation)
        for operation, permutation in permutations(size).items()
    }
    declared["Z2"] = model.is_spin_flip_symmetric()
    assert declared == exact


def test_the_cases_cover_broken_and_kept_symmetries():
    """Control: every operation is broken by some case and kept by another."""
    seen = {}
    for name, size, params, lattice in CASES:
        model = REGISTRED_MODELS[name](size, **params, **lattice).cm
        for operation, permutation in permutations(size).items():
            seen.setdefault(operation, set()).add(model.is_symmetric_under(permutation))
        seen.setdefault("Z2", set()).add(model.is_spin_flip_symmetric())
    assert all(
        values == {True, False}
        for operation, values in seen.items()
        if operation != "E"
    )


def test_a_staggered_field_breaks_the_translation_along_it():
    """Fields that alternate along y (axis 0): T_y broken, T_x and T_(2, 0) kept."""
    size = (4, 4)
    model = REGISTRED_MODELS["J1J2Square"](size, **J1J2, **PERIODIC).cm
    staggered = np.repeat(np.array([0.3, -0.3, 0.3, -0.3]), size[1])  # by row y
    model.onsite_terms = np.array([staggered, np.zeros(16), np.zeros(16)])
    assert model.is_symmetric_under(translation_permutation(size, (0, 1)))
    assert model.is_symmetric_under(translation_permutation(size, (2, 0)))
    assert not model.is_symmetric_under(translation_permutation(size, (1, 0)))
    hilbert = nk.hilbert.Spin(0.5, N=16)
    exact = commuting_operations(
        hilbert, model.build_hamiltonian(hilbert), permutations(size), spin_flip=False
    )
    declared = {
        operation: model.is_symmetric_under(permutation)
        for operation, permutation in permutations(size).items()
    }
    assert declared == exact
