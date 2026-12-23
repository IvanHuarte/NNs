"""
Sector compatibility of a simulation (Hydra/sector_compatibility.py): rule (a),
point group and momentum of each stage; rule (b), warm starts from stages and
from other runs; rule (f), pairing heads need Sz = 0; and the refusal at the start of VMC_simulation.py, before any
sampler is built.

Run (CPU is enough):
    JAX_PLATFORMS=cpu .venv/bin/python -m pytest pytests/test_irreps -q
"""

import copy
import json
import os
import sys

import jax
import pytest

jax.config.update("jax_enable_x64", True)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
sys.path.append(ROOT)
import VMC_simulation
from CouplingModel import ModelFactory
from Hydra.sector_compatibility import (
    IncompatibleSectorsError,
    check_sector_compatibility,
    require_compatible_sectors,
    stage_point_sectors,
)

SIZE = (4, 4)
NO_LOAD = {"parameters": False, "sampler": False, "checkpoint": 0, "load_from": []}


def read(name):
    with open(os.path.join(ROOT, name)) as f:
        return json.load(f)


def stage(q, **extra):
    """A stage projecting onto momentum q (ViT2D, tokens 1x1: exact momentum)."""
    template = {"Sequivariant": {"ViT2D": {}, "OutputHead": {}, "irrep": list(q)}}
    return {"template": template, **extra}


def config_nn(
    *stages, c4v=None, z2=None, load_model=None, token=(1, 1), contrast_cap=None
):
    """config2 + config3 of a small 4x4 evolution; c4v: irrep name or None;
    contrast_cap: bound of ContrastCap or None."""
    config = copy.deepcopy(read("config3_Hydra_NN.json"))
    config["storage"]["ViT2D"].update(
        token_size=list(token), embedding_d=4, n_heads=1, n_blocks=1, n_ffn_layers=1
    )
    config["storage"]["OutputHead"]["d_model"] = 4
    config["symm_wrapper"]["C4v"] = {"on": c4v is not None, "irrep": c4v or "A1"}
    config["symm_wrapper"]["Z2"].update(on=z2 is not None, trivial_Z2=z2 != 1)
    config["symm_wrapper"]["ContrastCap"].update(
        on=contrast_cap is not None, bound=contrast_cap or "symmetric"
    )
    config["selection"] = "T"
    config["T"] = {f"stage{k}": s for k, s in enumerate(stages)}
    config["load_model"] = copy.deepcopy(load_model or NO_LOAD)
    return config


# ----------------------------------------------------------------------------
# (f) pairing heads need Sz = 0


def pairing_stage():
    """A k = (0, 0) stage of ViT2D + BackflowPairingHead (Sequential)."""
    return {"template": {"Sequential": {"ViT2D": {}, "BackflowPairingHead": {}}}}


@pytest.mark.parametrize("sz_total", [None, 1])
def test_pairing_head_without_sz0_is_refused(sz_total):
    report = check_sector_compatibility(
        config_nn(stage((0, 0)), pairing_stage()), SIZE, sz_total=sz_total
    )

    assert [stage for stage, _ in report.errors] == ["stage1"]
    assert "sz_total" in report.errors[0][1]


def test_pairing_head_with_sz0_and_other_heads_without_it_pass():
    with_pairing = check_sector_compatibility(
        config_nn(pairing_stage()), SIZE, sz_total=0
    )
    without_pairing = check_sector_compatibility(
        config_nn(stage((0, 0))), SIZE, sz_total=None
    )

    assert with_pairing.errors == [] and without_pairing.errors == []


# ----------------------------------------------------------------------------
# (a) point group and momentum


@pytest.mark.parametrize("q", [(0, 0), (2, 2)])
def test_c4v_where_every_operation_keeps_q(q):
    report = check_sector_compatibility(config_nn(stage(q), c4v="B2", z2=0), SIZE)
    assert (report.errors, report.warnings) == ([], [])


@pytest.mark.parametrize("q", [(2, 0), (1, 0), (1, 1)])
def test_c4v_where_some_operation_moves_q(q):
    report = check_sector_compatibility(config_nn(stage(q), c4v="A1"), SIZE)
    assert len(report.errors) == 1
    where, message = report.errors[0]
    assert where == "stage0" and "C4" in message and "little group" in message


def test_c4v_at_x_names_its_little_group():
    report = check_sector_compatibility(config_nn(stage((2, 0)), c4v="A1"), SIZE)
    assert "C2v {E, C2, sigma_y, sigma_x}" in report.errors[0][1]


def test_strided_momentum_is_checked_modulo_the_stride():
    """Tokens 2x2 without coset: irrep (1, 0) of the token grid fixes q only
    modulo 2 (q_y odd, q_x even), and C4 swaps the parities; the class of
    (0, 0) keeps every operation."""
    refused = config_nn(stage((1, 0)), c4v="A1", token=(2, 2))
    sector = stage_point_sectors(refused, SIZE)[0]
    assert (sector.momentum, sector.stride) == ((1, 0), (2, 2))
    assert len(check_sector_compatibility(refused, SIZE).errors) == 1
    accepted = config_nn(stage((0, 0)), c4v="A1", token=(2, 2))
    assert check_sector_compatibility(accepted, SIZE).errors == []


def test_e_is_not_an_irrep_of_the_wrapper():
    report = check_sector_compatibility(config_nn(stage((0, 0)), c4v="E"), SIZE)
    assert len(report.errors) == 1 and "one-dimensional" in report.errors[0][1]


# ----------------------------------------------------------------------------
# (c) ContrastCap, with the wrapper's own rule


@pytest.mark.parametrize(
    "q, z2, c4v, bound, n_errors",
    [
        ((0, 0), 0, "A1", "symmetric", 0),
        ((2, 2), 1, None, "upper", 0),
        ((2, 2), 1, None, "symmetric", 1),  # lifts the zeros forced by symmetry
        ((1, 0), 0, None, "upper", 1),  # psi(Neel) = 0 by symmetry
        ((0, 0), 0, "B1", "upper", 1),
    ],
)
def test_contrast_cap_needs_its_anchor_in_the_sector(q, z2, c4v, bound, n_errors):
    cfg = config_nn(stage(q), z2=z2, c4v=c4v, contrast_cap=bound)
    errors = check_sector_compatibility(cfg, SIZE).errors
    assert len(errors) == n_errors
    assert all(message.startswith("ContrastCap:") for _, message in errors)


# ----------------------------------------------------------------------------
# (d) Real


@pytest.mark.parametrize(
    "q, token, n_errors",
    [
        ((0, 0), (1, 1), 0),
        ((2, 0), (1, 1), 0),
        ((2, 2), (1, 1), 0),
        ((1, 0), (1, 1), 1),  # psi + psi* adds (3, 0)
        ((1, 0), (2, 2), 0),  # modulo the stride 2, q = -q already
    ],
)
def test_real_needs_q_equal_to_minus_q(q, token, n_errors):
    cfg = config_nn(stage(q), z2=0, token=token)
    cfg["symm_wrapper"]["Real"] = {"on": True}
    errors = check_sector_compatibility(cfg, SIZE).errors
    assert len(errors) == n_errors
    assert all("Real" in message for _, message in errors)


# ----------------------------------------------------------------------------
# (e) symmetries of H, as the coupling model declares them


def models(lattice=None, **params):
    """Coupling models of a 4x4 J1-J2 sweep (two points of J2)."""
    config1 = read("config1_CM.json") | {
        "sizes": [list(SIZE)],
        "kwargs_lattice": lattice or {"bc": "periodic", "order": "default_2"},
    }
    config1["CM"] = {
        "selection": "J1J2Square",
        "J1J2Square": {"J1": 1.0, "J2_list": [0.0, 0.5], **params},
    }
    return ModelFactory(SIZE, config1).coupling_models()


def test_symmetric_model_accepts_every_projection():
    cfg = config_nn(stage((2, 2)), c4v="B2", z2=1)
    report = check_sector_compatibility(cfg, SIZE, models=models())
    assert (report.errors, report.warnings) == ([], [])


def test_open_boundaries_refuse_a_momentum():
    cfg = config_nn(stage((0, 0)), z2=0)
    report = check_sector_compatibility(
        cfg, SIZE, models=models({"bc": "open", "order": "default_2"})
    )
    assert len(report.errors) == 1 and "T(1, 0), T(0, 1)" in report.errors[0][1]
    no_momentum = config_nn(
        {"template": {"Sequential": {"ViT2D": {}, "OutputHead": {}}}}, z2=0
    )
    assert (
        check_sector_compatibility(
            no_momentum, SIZE, models=models({"bc": "open", "order": "default_2"})
        ).errors
        == []
    )


def test_a_longitudinal_field_refuses_z2_at_any_point_of_the_sweep():
    cfg = config_nn(stage((0, 0)), z2=0)
    report = check_sector_compatibility(
        cfg, SIZE, models=models(fields=[0.0, 0.0, 0.2])
    )
    assert len(report.errors) == 1 and report.errors[0][1].split(" needs ")[
        1
    ].startswith("Z2")


def test_a_snake_order_refuses_c4v():
    cfg = config_nn(stage((0, 0)), c4v="A1")
    lattice = {"bc": "periodic", "order": "snake_2"}
    report = check_sector_compatibility(cfg, SIZE, models=models(lattice))
    assert len(report.errors) == 1 and "C4, C4^3" in report.errors[0][1]


def test_a_model_without_declaration_is_assumed_symmetric_with_a_warning():
    cfg = config_nn(stage((2, 0)), z2=0)
    report = check_sector_compatibility(cfg, SIZE, models=[object()])
    assert report.errors == [] and report.warnings[0][0] == "model"


# ----------------------------------------------------------------------------
# (b) warm starts between stages


def test_point_projection_of_the_stage_before():
    """stage1 turns C4v on over the (q, z2) of stage0 (default load: everything)."""
    cfg = config_nn(
        stage((2, 2)), stage((2, 2), symm_wrapper={"C4v": {"on": True}}), z2=1
    )
    report = check_sector_compatibility(cfg, SIZE)
    assert (report.errors, report.warnings, report.notes) == ([], [], [])


def test_point_projection_of_another_momentum():
    cfg = config_nn(stage((1, 0)), stage((0, 0), symm_wrapper={"C4v": {"on": True}}))
    report = check_sector_compatibility(cfg, SIZE)
    assert len(report.errors) == 1
    assert report.errors[0][0] == "stage1, load from stage0"


def test_point_projection_of_another_parity():
    cfg = config_nn(
        stage((0, 0)),
        stage((0, 0), symm_wrapper={"C4v": {"on": True}, "Z2": {"trivial_Z2": False}}),
        z2=0,
    )
    assert len(check_sector_compatibility(cfg, SIZE).errors) == 1


def coset_stage(q, **extra):
    """A stage with the coset (2, 2) of a 2x2-token backbone: exact momentum q."""
    exact = stage(q, **extra)
    exact["template"]["Sequivariant"]["coset"] = [2, 2]
    return exact


def test_point_projection_of_a_larger_sector_is_noted():
    """C4v alone first (stride class of q, no Z2), then the coset and the spin
    flip: the sector of stage1 lies in that of stage0, whose state it projects."""
    cfg = config_nn(
        stage((0, 0)),
        coset_stage((0, 0), symm_wrapper={"Z2": {"on": True}}),
        c4v="A1",
        token=(2, 2),
    )
    report = check_sector_compatibility(cfg, SIZE)
    assert (report.errors, report.warnings) == ([], [])
    assert len(report.notes) == 1 and "larger sector" in report.notes[0]


def test_parity_added_under_the_point_projection_is_noted():
    """Exact momentum: C4v alone first, the spin flip from stage1 on."""
    cfg = config_nn(
        stage((0, 0)), stage((0, 0), symm_wrapper={"Z2": {"on": True}}), c4v="A1"
    )
    report = check_sector_compatibility(cfg, SIZE)
    assert report.errors == [] and "larger sector" in report.notes[0]


def test_point_projection_dropping_the_parity_of_its_source():
    """The other way round: stage1 drops the Z2 of stage0, so its sector does not
    lie in the source's."""
    cfg = config_nn(
        stage((0, 0)),
        stage((0, 0), symm_wrapper={"Z2": {"on": False}}),
        c4v="A1",
        z2=0,
    )
    assert len(check_sector_compatibility(cfg, SIZE).errors) == 1


def test_point_projection_outside_the_stride_class_of_its_source():
    """An exact momentum that is not in the stride class of the source."""
    cfg = config_nn(
        stage((1, 0)),
        coset_stage((0, 0), symm_wrapper={"C4v": {"on": True}}),
        token=(2, 2),
    )
    report = check_sector_compatibility(cfg, SIZE)
    assert len(report.errors) == 1
    assert report.errors[0][0] == "stage1, load from stage0"


def test_another_point_irrep():
    cfg = config_nn(
        stage((0, 0)), stage((0, 0), symm_wrapper={"C4v": {"irrep": "B1"}}), c4v="A1"
    )
    report = check_sector_compatibility(cfg, SIZE)
    assert len(report.errors) == 1 and "C4v:A1" in report.errors[0][1]


def test_dropping_the_point_projection_is_warned():
    cfg = config_nn(
        stage((0, 0)), stage((0, 0), symm_wrapper={"C4v": {"on": False}}), c4v="A1"
    )
    report = check_sector_compatibility(cfg, SIZE)
    assert report.errors == [] and len(report.warnings) == 1


def test_warm_start_across_sectors_without_point_group_is_noted():
    """Siblings of a stride class start from their representative."""
    cfg = config_nn(stage((1, 0)), stage((3, 0)), z2=0)
    report = check_sector_compatibility(cfg, SIZE)
    assert (report.errors, report.warnings) == ([], [])
    assert len(report.notes) == 1 and "across sectors" in report.notes[0]


def test_random_initialization_loads_nothing():
    cfg = config_nn(
        stage((1, 0)), stage((0, 0), load=[], symm_wrapper={"C4v": {"on": True}})
    )
    assert check_sector_compatibility(cfg, SIZE).errors == []


# ----------------------------------------------------------------------------
# (b) warm starts from another run (load_model)


@pytest.fixture
def source_run(tmp_path):
    """Writes a finished run of two stages, (1, 0) then (0, 0), z2 even."""

    def write(c4v=None):
        folder = tmp_path / "UUID_src"
        (folder / "config_files").mkdir(parents=True, exist_ok=True)
        cfg = config_nn(stage((1, 0)), stage((0, 0)), c4v=c4v, z2=0)
        config2 = {key: cfg[key] for key in ("selection", "load_model", "T")}
        config3 = {key: cfg[key] for key in ("print_arch", "symm_wrapper", "storage")}
        config1 = read("config1_CM.json") | {"sizes": [list(SIZE)]}
        for name, config in (("c1", config1), ("c2", config2), ("c3", config3)):
            (folder / "config_files" / f"{name}.json").write_text(json.dumps(config))
        results = folder / "M_results_x.json"
        results.write_text(json.dumps({"NN": {"name": "T_stage1"}}))
        return folder, results

    return write


def warm_start(path, q=(0, 0), c4v="A1"):
    load_model = {**NO_LOAD, "parameters": True, "load_from": [str(path)]}
    first = stage(q, load=[["stageX0", "A", "A"]])
    return config_nn(first, c4v=c4v, z2=0, load_model=load_model)


def test_load_model_from_a_run_of_the_same_sector(source_run):
    _, results = source_run()
    report = check_sector_compatibility(warm_start(results), SIZE)
    assert (report.errors, report.warnings) == ([], [])


def test_load_model_from_a_run_of_another_momentum(source_run):
    _, results = source_run()
    report = check_sector_compatibility(warm_start(results, q=(2, 2)), SIZE)
    assert len(report.errors) == 1 and "q=(0, 0)" in report.errors[0][1]


def test_load_model_reads_the_stage_of_a_best_path(source_run):
    folder, _ = source_run()
    best = folder / "M_best.orbax" / "best"
    assert check_sector_compatibility(warm_start(best / "stage1"), SIZE).errors == []
    assert (
        len(check_sector_compatibility(warm_start(best / "stage0"), SIZE).errors) == 1
    )


def test_load_model_from_a_run_of_another_point_irrep(source_run):
    _, results = source_run(c4v="B1")
    report = check_sector_compatibility(warm_start(results, c4v="A1"), SIZE)
    assert len(report.errors) == 1 and "C4v:B1" in report.errors[0][1]


def test_a_broken_source_run_is_only_warned(source_run):
    """A malformed results json or a config_files entry without its keys."""
    folder, results = source_run()
    results.write_text("{not json")
    report = check_sector_compatibility(warm_start(results), SIZE)
    assert report.errors == [] and "JSONDecodeError" in report.warnings[0][1]
    source_run()
    (folder / "config_files" / "c1.json").write_text(
        json.dumps({"sizes": [], "CM": {}})
    )
    report = check_sector_compatibility(warm_start(results), SIZE)
    assert report.errors == [] and "IndexError" in report.warnings[0][1]


def test_unreadable_source_is_warned_and_skipped_paths_noted(tmp_path):
    missing = tmp_path / "nowhere" / "M_results.json"
    report = check_sector_compatibility(warm_start(missing), SIZE)
    assert report.errors == [] and len(report.warnings) == 1
    skipped = check_sector_compatibility(warm_start(missing), SIZE, check_sources=False)
    assert skipped.warnings == [] and "not checked" in skipped.notes[0]


# ----------------------------------------------------------------------------
# Callers


def test_require_raises_with_every_error():
    """Rule (a) in both stages and rule (b) in the load of stage1."""
    cfg = config_nn(stage((2, 0)), stage((1, 0)), c4v="A1")
    with pytest.raises(IncompatibleSectorsError) as info:
        require_compatible_sectors(cfg, SIZE)
    errors = str(info.value).splitlines()[1:]
    assert [line.split(":")[0].strip() for line in errors] == [
        "stage0",
        "stage1",
        "stage1, load from stage0",
    ]


def test_vmc_simulation_refuses_before_any_run(tmp_path, monkeypatch):
    """main() checks every size first: no run folder, no sampler, no ED."""
    cfg = config_nn(stage((2, 0)), c4v="A1")
    config0 = read("config0.json") | {"write_folder_sim": str(tmp_path / "runs") + "/"}
    config1 = read("config1_CM.json") | {"sizes": [list(SIZE)]}
    config2 = {key: cfg[key] for key in ("selection", "load_model", "T")}
    config3 = {key: cfg[key] for key in ("print_arch", "symm_wrapper", "storage")}
    paths = []
    for i, config in enumerate((config0, config1, config2, config3)):
        path = tmp_path / f"config{i}.json"
        path.write_text(json.dumps(config))
        paths.append(str(path))

    def no_sampler(*args, **kwargs):
        raise AssertionError("the sampler was built before the sector check")

    monkeypatch.setattr(VMC_simulation, "SamplerFactory", no_sampler)
    monkeypatch.setattr(
        VMC_simulation, "parse_args", lambda: type("Args", (), {"config": paths})
    )
    with pytest.raises(IncompatibleSectorsError):
        VMC_simulation.main()
    assert not (tmp_path / "runs").exists()
