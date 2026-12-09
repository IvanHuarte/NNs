"""State specs and the states listed in a run folder (no JAX)."""

import pytest

from autoplots.saved_state import (
    SavedStateError,
    StateSpec,
    list_states,
    parse_state_spec,
    state_paths,
)


@pytest.mark.parametrize(
    "text, spec, tag",
    [
        ("best", StateSpec("best"), "best"),
        ("best_energy:stage1", StateSpec("best_energy", stage=1), "best_energy_stage1"),
        ("checkpoint:3500", StateSpec("checkpoint", epoch=3500), "checkpoint_3500"),
        ("final", StateSpec("final"), "final"),
    ],
)
def test_parse_state_spec(text, spec, tag):
    assert parse_state_spec(text) == spec
    assert spec.tag == tag


@pytest.mark.parametrize(
    "text", ["bestt", "best:1", "checkpoint", "checkpoint:x", "final:3"]
)
def test_bad_state_spec(text):
    with pytest.raises(SavedStateError, match="not understood"):
        parse_state_spec(text)


def make_run(tmp_path):
    best = tmp_path / "sim_best.orbax"
    for mode in ("best", "best_energy"):
        for stage in (0, 1):
            (best / mode / f"stage{stage}" / "parameters").mkdir(parents=True)
    (best / "best" / "stage2.new").mkdir()  # being written: not a state yet
    for epoch in (0, 500, 1000):
        (tmp_path / "sim_checkpoint.orbax" / str(epoch) / "parameters").mkdir(
            parents=True
        )
    return tmp_path


def test_list_states(tmp_path):
    assert list_states(make_run(tmp_path)) == [
        "best:stage0",
        "best:stage1",
        "best_energy:stage0",
        "best_energy:stage1",
        "checkpoint:0",
        "checkpoint:500",
        "checkpoint:1000",
    ]


def test_state_paths_default_to_last_stage(tmp_path):
    params, sampler = state_paths(make_run(tmp_path), parse_state_spec("best"))
    assert params.endswith("best/stage1/parameters")
    assert sampler.endswith("best/stage1/sampler_state")


def test_missing_state_lists_the_saved_ones(tmp_path):
    with pytest.raises(SavedStateError, match="checkpoint:500"):
        state_paths(make_run(tmp_path), parse_state_spec("checkpoint:7"))
