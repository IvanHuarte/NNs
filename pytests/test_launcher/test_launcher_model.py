"""launcher/ without the interface: values, template, schedule, files and commands."""

import asyncio
import json
import os

import pytest

from launcher import architecture as arch
from launcher import launch, schedule
from launcher.experiment import CONFIG_NAMES, Experiment, ExperimentError
from launcher.hosts import (
    HOSTS,
    RunSettings,
    adapt_to_host,
    host_problems,
    submitted_job,
)
from launcher.postprocess import PRESETS
from launcher.sweeps import n_sweep_points, toggle_sweep
from launcher.values import ValueTextError, format_value, parse_value

# ------------------------------------------------------------------ values


@pytest.mark.parametrize(
    "value",
    [
        0,
        0.5,
        True,
        None,
        [2, 2],
        {"c": 8.0},
        "sgd",
        "exp(0.007,0.0005)",
        "0",
        "",
        "null",
    ],
)
def test_value_survives_the_input_box(value):
    back = parse_value(format_value(value))
    assert back == value and type(back) is type(value)


@pytest.mark.parametrize("text", ["[2, 2", "{", '"abc', "  "])
def test_broken_json_is_refused(text):
    with pytest.raises(ValueTextError):
        parse_value(text)


# ---------------------------------------------------------------- template


def test_built_template_has_the_submodules_before_the_options(catalog):
    """Hydra numbers the submodules by position, options included."""
    template = {}
    root = arch.add_module(template, (), "Sequivariant", catalog)
    arch.add_module(template, root, "CvT3", catalog)
    arch.add_module(template, root, "OutputHead", catalog)
    assert list(template["Sequivariant"]) == ["CvT3", "OutputHead", "irrep"]


def test_a_repeated_module_gets_a_suffix_and_keeps_its_class(catalog):
    template = {"Sequential": {"MLP": {}}}
    path = arch.add_module(template, ("Sequential",), "MLP", catalog)
    assert path[-1] == "MLP_2" and arch.class_name(path[-1]) == "MLP"


def test_modules_go_only_where_they_fit(catalog):
    template = {"SplitTraining": {"CvT3": {}, "MLP": {}}}
    with pytest.raises(arch.TemplateError):
        arch.add_module(template, ("SplitTraining",), "CNN", catalog)
    with pytest.raises(arch.TemplateError):
        arch.add_module(template, ("SplitTraining", "CvT3"), "CNN", catalog)
    with pytest.raises(arch.TemplateError):
        arch.replace_module(template, ("SplitTraining",), "CvT3", catalog)


def test_replace_and_move_keep_the_rest(catalog):
    template = {"Sequivariant": {"CvT3": {}, "OutputHead": {}, "irrep": [2, 2]}}
    path = arch.replace_module(template, ("Sequivariant", "CvT3"), "ViT2D", catalog)
    assert path == ("Sequivariant", "ViT2D")
    assert list(template["Sequivariant"]) == ["ViT2D", "OutputHead", "irrep"]
    arch.move_module(template, path, 1)
    assert list(template["Sequivariant"]) == ["OutputHead", "ViT2D", "irrep"]
    arch.move_module(template, path, 1)  # already the last one
    assert list(template["Sequivariant"]) == ["OutputHead", "ViT2D", "irrep"]


def test_template_problems_name_the_missing_option(catalog):
    template = {"Sequivariant": {"CvT3": {}, "irrep": [0, 0]}}
    problems = arch.template_problems(template, {"CvT3": {"channels": [8]}}, catalog)
    assert "CvT3: falta attn_heads" in problems
    assert not any("channels" in p or "final_architecture" in p for p in problems)


@pytest.mark.parametrize(
    "irrep, z2, name",
    [
        ([2, 2], {"on": True, "trivial_Z2": False}, "CvT3OH221"),
        ([10, 0], {"on": False, "trivial_Z2": False}, "CvT3OH10.0.0"),
    ],
)
def test_name_by_the_convention(catalog, irrep, z2, name):
    template = {"Sequivariant": {"CvT3": {}, "OutputHead": {}, "irrep": irrep}}
    assert arch.experiment_name(template, {"Z2": z2}, catalog) == name


# ----------------------------------------------------- schedule and sweeps


def test_the_schedule_follows_the_stages(experiment):
    plan = experiment.sim["schedule"]
    plan["diag_shift"] = ["lin(1e-3,1e-4)"]
    experiment.evolution["stage1"] = arch.new_stage(experiment.evolution)
    experiment.match_schedule()
    assert schedule.n_stages(plan) == 2 and len(plan["diag_shift"]) == 2
    schedule.set_period(plan, 1, 0, 0, "epochs_struct", 300)
    assert schedule.total_epochs(plan) == 800  # stage0 keeps its own 500


def test_periods_are_added_and_removed_in_the_three_lists(experiment):
    plan = experiment.sim["schedule"]
    schedule.add_period(plan, 0)
    schedule.set_period(plan, 0, 0, 1, "lr_struct", ["exp(0.01,0.001)"])
    assert schedule.get_period(plan, 0, 0, 1) == (500, ["A"], ["exp(0.01,0.001)"])
    schedule.remove_period(plan, 0, 0, 0)
    assert schedule.periods(plan, 0) == [(0, 0)]
    schedule.remove_period(plan, 0, 0, 0)  # the only one stays
    assert schedule.get_period(plan, 0, 0, 0)[2] == ["exp(0.01,0.001)"]


def test_sweep_of_a_model_parameter(experiment):
    cm = experiment.cm
    block = cm["CM"]["J1J2Square"]
    block["J2_list"] = [0.4, 0.5, 0.6]
    toggle_sweep(block, "J1")
    assert list(block) == ["J1_list", "J2_list", "fields"]
    assert n_sweep_points(cm) == 3
    cm["mode"] = "zip"
    assert n_sweep_points(cm) == 1
    toggle_sweep(block, "J2_list")
    assert block["J2"] == 0.4


# ------------------------------------------------------------------- files


def test_written_simulation_loads_back(experiment, tmp_path):
    experiment.steps = [PRESETS["reeval"].step()]
    experiment.run = RunSettings(host="cesga", n_gpus=2, partition="medium")
    paths = experiment.write(str(tmp_path))
    assert [os.path.basename(p) for p in paths] == [*CONFIG_NAMES, "postprocess.json"]
    folder = tmp_path / experiment.relative_folder
    loaded = Experiment.load(str(folder))
    assert loaded.documents() == experiment.documents()
    assert loaded.run == experiment.run and loaded.name == experiment.name
    # pile -R of the clusters takes every JSON of config_files/
    assert not (folder / "config_files" / "run.json").exists()


def test_only_the_selected_evolution_is_written(experiment):
    hydra = experiment.documents()["config2_Hydra.json"]
    assert set(hydra) == {"selection", "load_model", experiment.selection}


def test_without_steps_an_old_postprocess_file_goes(experiment, tmp_path):
    experiment.steps = [PRESETS["reeval"].step()]
    old = experiment.write(str(tmp_path))[-1]
    experiment.steps = []
    experiment.write(str(tmp_path))
    assert not os.path.exists(old)


def test_names_cannot_leave_the_configurations_folder(experiment, tmp_path):
    experiment.name = "../fuera"
    with pytest.raises(ExperimentError):
        experiment.write(str(tmp_path))


# ---------------------------------------------------------- hosts and pile


def test_pile_line_of_each_host(experiment):
    experiment.run = RunSettings(host="agustina", gpu_type="h100", n_gpus=2)
    experiment.steps = [PRESETS["reeval"].step()]
    line = launch.pile_line(experiment)
    assert line.startswith("cd /home/ihuarte/Escritorio/Ivan/NNs && PATH=$HOME/tools:")
    assert "SBATCH_ACCOUNT=smairt" in line and "-g 2 -w h100" in line
    assert "-s run_pipeline.py" in line and ",postprocess.json " in line
    assert " -J " not in line and " -t " not in line

    experiment.steps = []
    experiment.run = RunSettings(host="cesga", time_limit="0-05:30:00", after_job="123")
    line = launch.pile_line(experiment)
    assert "-s VMC_simulation.py" in line
    assert "-t 0-05:30:00 -d 123 -R /home/csic/atm/ihf/" in line

    experiment.run = RunSettings(time_limit="0-05:30:00")
    line = launch.pile_line(experiment)
    assert " -t " not in line and "-J c4_CvT3OH000" in line


def test_changing_host_drops_what_the_new_one_lacks():
    settings = RunSettings(
        host="agustina", gpu_type="h100", partition="rasmia_hopper", n_gpus=4
    )
    settings.host = "cesga"
    adapt_to_host(settings)
    assert (settings.gpu_type, settings.partition, settings.n_gpus) == ("", "", 2)


@pytest.mark.parametrize(
    "wrong",
    [{"n_gpus": 5}, {"n_gpus": "2"}, {"time_limit": "5h"}, {"after_job": "x"}]
    + [{"node": "a; rm"}],
)
def test_host_problems(wrong):
    assert host_problems(RunSettings(host="cesga")) == []
    assert len(host_problems(RunSettings(host="cesga", **wrong))) == 1


def test_job_id_only_from_sbatch():
    assert submitted_job("12\nSubmitted batch job 345\n") == "345"
    assert submitted_job("12\nsbatch: error: invalid partition") is None


def test_float64_on_a_slow_gpu_is_a_warning(experiment, catalog, repo):
    experiment.run = RunSettings(host="agustina", gpu_type="l40s")
    found = launch.problems(experiment, catalog, repo)
    assert any("float64" in w for w in found.warnings)
    experiment.run.gpu_type = "h100"
    found = launch.problems(experiment, catalog, repo)
    assert not any("float64" in w for w in found.warnings)


def test_wrong_steps_stop_the_launch(experiment, catalog, repo):
    experiment.run = RunSettings(host="cesga")
    experiment.steps = [{"script": "missing.py", "args": [], "each": "run"}]
    assert len(launch.problems(experiment, catalog, repo).errors) == 1


# -------------------------------------------------------------- submission


@pytest.fixture
def fake_host(monkeypatch, tmp_path):
    """The local host in tmp_path, with a pile that prints what it receives."""
    import dataclasses

    tools = tmp_path / "bin"
    tools.mkdir()
    pile = tools / "pile"
    pile.write_text(
        '#!/bin/bash\necho "args: $*"\necho "jax: [$JAX_PLATFORMS]"\n'
        '[ -e reject ] || echo "Submitted batch job 77"\n'
    )
    pile.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tools}:{os.environ['PATH']}")
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    host = dataclasses.replace(HOSTS["local"], repo=str(tmp_path))
    monkeypatch.setitem(HOSTS, "local", host)
    return tmp_path


def test_submit_queues_and_records_the_job(experiment, fake_host):
    experiment.write(str(fake_host))
    lines = []
    job_id = asyncio.run(launch.submit(experiment, str(fake_host), lines.append))
    assert job_id == "77"
    assert "jax: []" in lines  # a job must not inherit JAX_PLATFORMS=cpu
    record = (fake_host / "Simulation_configurations" / "launches.tsv").read_text()
    assert record.split("\t")[1:5] == ["local", "77", "prueba_0", "c4_CvT3OH000"]


def test_a_rejected_job_is_an_error(experiment, fake_host):
    experiment.write(str(fake_host))
    (fake_host / "reject").touch()
    with pytest.raises(launch.LaunchError):
        asyncio.run(launch.submit(experiment, str(fake_host), print))


def test_the_dry_run_accepts_and_refuses(experiment, tmp_path, repo):
    """validate_configs.py on the files as written."""

    async def both():
        python = launch.find_python(repo)
        good = experiment.write(str(tmp_path / "good"))
        experiment.nn["storage"]["CvT3"]["attn_heads"] = [7]  # 30 channels
        bad = experiment.write(str(tmp_path / "bad"))
        return await asyncio.gather(
            *(
                launch.validate(experiment, paths, repo, python, lambda line: None)
                for paths in (good, bad)
            )
        )

    assert asyncio.run(both()) == [True, False]


def test_run_settings_ignore_unknown_keys():
    assert RunSettings.from_dict(json.loads('{"n_gpus": 2, "old": 1}')).n_gpus == 2
