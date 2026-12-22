"""
validate_configs.py: checks of the four JSON before a launch, all reported
at once, only on the selected entries.

Run (CPU is enough):
    JAX_PLATFORMS=cpu .venv/bin/python -m pytest pytests/test_validate_configs -q
"""

import copy
import json
import os
import re
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
sys.path.append(ROOT)
import validate_configs
from validate_configs import validate

STAGE = {"template": {"Sequential": {"ViT2D": {}, "OutputHead": {}}}}
CONFIG2 = {
    "selection": "TestViT",
    "load_model": {
        "parameters": False,
        "sampler": False,
        "checkpoint": 0,
        "load_from": [],
    },
    "TestViT": {"stage0": copy.deepcopy(STAGE), "stage1": copy.deepcopy(STAGE)},
    "Broken": {"stage0": {}},  # not selected: never reported
}
CONFIG3_STORAGE = {
    "ViT2D": {
        "token_size": [1, 2],
        "embedding_d": 8,
        "n_heads": 2,
        "n_blocks": 1,
        "n_ffn_layers": 1,
        "final_architecture": None,
    },
    "OutputHead": {"d_model": 8, "only_phase": False},
}


def repository_config(name):
    with open(os.path.join(ROOT, name)) as f:
        return json.load(f)


@pytest.fixture
def configs(tmp_path):
    """Four small valid configurations (4x4 J1-J2, two stages); returns (dicts, writer)."""
    config0 = repository_config("config0.json")
    config0["write_folder_sim"] = str(tmp_path / "runs") + "/"
    config0.pop("network_dtype", None)
    config0.pop("matmul_precision", None)
    config0["sampler"]["selection"] = "metropolis"
    config0["sampler"]["metropolis"] = {
        "sampler": {"rules": ["Exchange"], "prules": [1.0], "initial_state": "hilbert"},
        "n_chains_per_rank": 16,
        "n_samples_per_chain": 8,
    }
    config0["sampler"].update(chunk_vstate=64, chunk_sampler=None)
    config0["schedule"] = {
        "learning_rate": {
            "epochs_struct": [[[3]], [[3]]],
            "modes_struct": [[[["A"]]], [[["A"]]]],
            "lr_struct": [[[[0.01]]], [[[0.01]]]],
            "rescale": 1.0,
        },
        "sampler": {},
        "diag_shift": "lin(0.0001,0.0001,6)",
    }
    config0["callback"] = {
        "keeper": True,
        "energy_plot": False,
        "modphase": False,
        "sanity": False,
        "leaves_gradient": False,
        "checkpoint": False,
        "keeper_setup": {"mode": ["best", "pareto"], "orbax": True, "save_every": 50},
    }
    config1 = repository_config("config1_CM.json")
    config1["sizes"] = [[4, 4]]
    config1["CM"]["selection"] = "J1J2Square"
    config1["CM"]["J1J2Square"] = {
        "J1": 1.0,
        "J2_list": [0.5],
        "fields": [0.0, 0.0, 0.0],
    }
    config3 = repository_config("config3_Hydra_NN.json")
    config3["storage"] = copy.deepcopy(CONFIG3_STORAGE)
    dicts = [config0, config1, copy.deepcopy(CONFIG2), config3]

    def write():
        paths = []
        for i, config in enumerate(dicts):
            path = tmp_path / f"config{i}.json"
            path.write_text(json.dumps(config))
            paths.append(str(path))
        return paths

    return dicts, write


def test_valid_configurations_pass_the_dry_run(configs):
    _, write = configs
    report = validate(write())
    assert report.errors == [] and report.warnings == []
    assert any("2 stage(s)" in note for note in report.notes)


def test_all_errors_at_once(configs):
    (config0, *_), write = configs
    config0["network_dtype"], config0["matmul_precision"] = "float32", "tensorfloat32"
    config0["sampler"]["chunk_vstate"] = 100  # does not divide 16 x 8
    config0["callback"]["keeper_setup"]["mode"] = ["pareto", "best"]
    config0["callback"]["keeper_setup"]["vscore_mx"] = 0.1
    report = validate(write(), build=False)
    assert len(report.errors) == 3
    assert any("matmul_precision" in e and "highest" in e for e in report.errors)
    assert any("chunk_vstate" in e for e in report.errors)
    assert any("primary" in e for e in report.errors)
    assert report.warnings == [
        "config0.callback.keeper_setup: unknown key 'vscore_mx' (never read)"
    ]


def test_only_the_selected_entries_are_checked(configs):
    (config0, config1, config2, _), write = configs
    config0["sampler"]["nkARSampler"] = {"n_chains_per_rank": -1}  # not selected
    config1["CM"]["IsingSquare"] = {"broken": True}
    config2["Other"] = {"no_stage0": True}
    assert validate(write(), build=False).errors == []


def test_missing_selections(configs):
    (config0, _, config2, _), write = configs
    config2["selection"] = "Nope"
    config0["VMC"]["selection"] = "vmc_unknown"
    errors = validate(write(), build=False).errors
    assert any(e.startswith("config2:") and "'Nope'" in e for e in errors)
    assert any(e.startswith("config0.VMC:") for e in errors)


def test_a_stage_change_that_would_fail(configs):
    (_, _, config2, _), write = configs
    config2["TestViT"]["stage1"]["template"] = {
        "Sequential": {"NotAModule": {}, "OutputHead": {}}
    }
    errors = validate(write()).errors
    assert len(errors) == 1 and "change to stage 1" in errors[0]


def test_warm_start_sources(configs, tmp_path):
    (_, _, config2, _), write = configs
    config2["load_model"].update(
        parameters=True, load_from=[str(tmp_path / "missing_results.json")]
    )
    errors = validate(write(), build=False).errors
    assert len(errors) == 1 and "load_from" in errors[0]
    assert validate(write(), skip_paths=True, build=False).errors == []


def test_warm_start_needs_a_stage0_load(configs, tmp_path):
    (_, _, config2, _), write = configs
    config2["load_model"].update(
        parameters=True, load_from=[str(tmp_path / "source_best.orbax/best")]
    )
    errors = validate(write(), skip_paths=True).errors
    assert len(errors) == 1 and "Stage0LoadError" in errors[0]
    config2["TestViT"]["stage0"]["load"] = [["stageX0", "A", "A"]]
    assert validate(write(), skip_paths=True).errors == []


def test_exit_code(configs):
    (config0, *_), write = configs
    assert validate_configs.main([f"-c={p}" for p in write()] + ["--no-build"]) == 0
    config0["callback"]["keeper"] = False
    assert validate_configs.main([f"-c={p}" for p in write()] + ["--no-build"]) == 1


def keys_read(source, name):
    """Keys read as name["key"] or name.get("key", ...) in the source."""
    return set(re.findall(rf'\b{name}(?:\.get\(|\[)"(\w+)"', source))


def test_known_keys_follow_the_callback_factory():
    with open(os.path.join(ROOT, "Hydra/callback/__init__.py")) as f:
        source = f.read()
    assert keys_read(source, "config") == validate_configs.CALLBACK_KEYS
    assert keys_read(source, "ks") == validate_configs.KEEPER_SETUP_KEYS


def test_symmetry_sectors(configs):
    """C4v at q = (2, 0) of the 4x4 lattice (little group C2v) is an error of
    each stage, found without building; at (2, 2) the run passes the dry run."""
    (_, _, config2, config3), write = configs
    config3["storage"]["ViT2D"]["token_size"] = [1, 1]
    config3["symm_wrapper"]["C4v"] = {"on": True, "irrep": "A1"}
    for name in ("stage0", "stage1"):
        config2["TestViT"][name]["template"] = {
            "Sequivariant": {"ViT2D": {}, "OutputHead": {}, "irrep": [2, 0]}
        }
    errors = validate(write(), build=False).errors
    assert [e.split(":")[0] for e in errors] == [
        "size [4, 4], stage0",
        "size [4, 4], stage1",
    ]
    assert all("C2v" in e for e in errors)
    for name in ("stage0", "stage1"):
        config2["TestViT"][name]["template"]["Sequivariant"]["irrep"] = [2, 2]
    report = validate(write())
    assert report.errors == [] and report.warnings == []
