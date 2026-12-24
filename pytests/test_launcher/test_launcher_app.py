"""
The windows of the launcher, driven with the keyboard-free Pilot of Textual.
The .venv of the simulations has no Textual (docs/12_lanzador_tui.md says how to
run these); without it they are skipped.
"""

import asyncio
import json

import pytest

pytest.importorskip("textual")

from textual.widgets import Button, Input, Select, Static, Switch  # noqa: E402

from launcher import launch  # noqa: E402
from launcher.app import ConfirmScreen, LauncherApp  # noqa: E402
from launcher.architecture_pane import ArchitecturePane, NodeProperties  # noqa: E402
from launcher.config_panes import HamiltonianPane, TrainingPane  # noqa: E402
from launcher.fields import FieldRow, NewOption  # noqa: E402
from launcher.job_panes import PostprocessPane, RunPane, RunSettingsForm  # noqa: E402


def drive(repo, catalog, scenario, size=(140, 50)):
    """Run scenario(app, pilot) on a fresh launcher."""

    async def session():
        app = LauncherApp(repo, catalog, launch.find_python(repo))
        async with app.run_test(size=size) as pilot:
            await pilot.pause()
            await scenario(app, pilot)

    asyncio.run(session())


def row(parent, label):
    """The row of parent with this label."""
    rows = [r for r in parent.query(FieldRow) if label in (r.entry.label, r.entry.key)]
    assert len(rows) == 1, f"{label}: {len(rows)} rows"
    return rows[0]


async def settle(pilot):
    for _ in range(3):
        await pilot.pause()


async def type_in(pilot, field, text):
    field.query_one(Input).value = text
    await settle(pilot)


async def choose(pilot, field, value):
    field.query_one(Select).value = value
    await settle(pilot)


async def press(pilot, parent, selector):
    parent.query(selector).first(Button).press()
    await settle(pilot)


def test_opening_every_window_changes_nothing(repo, catalog):
    async def scenario(app, pilot):
        before = json.dumps(app.experiment.documents())
        for tab in ("architecture", "sampler", "training", "callbacks", "warm-start"):
            app.query_one("#configuration-tabs").active = tab
            await settle(pilot)
        await pilot.press("f2")
        await pilot.press("f3")
        await settle(pilot)
        assert json.dumps(app.experiment.documents()) == before

    drive(repo, catalog, scenario)


def test_hamiltonian(repo, catalog):
    async def scenario(app, pilot):
        pane, cm = app.query_one(HamiltonianPane), app.experiment.cm
        await type_in(pilot, row(pane, "tamaños"), "[[6, 6]]")
        await type_in(pilot, row(pane, "J2"), "[0.4, 0.5]")
        assert cm["sizes"] == [[6, 6]]
        assert cm["CM"]["J1J2Square"]["J2_list"] == [0.4, 0.5]
        assert "J1J2Square 6x6 · 2 punto(s)" in str(
            app.query_one("#summary", Static).content
        )
        await choose(pilot, row(pane, "modelo"), "SSMSquare")
        await type_in(pilot, row(pane, "Jp"), "[1.2]")
        assert cm["CM"]["SSMSquare"]["Jp_list"] == [1.2]

    drive(repo, catalog, scenario)


def test_an_invalid_text_keeps_the_value_and_stops_the_run(repo, catalog):
    async def scenario(app, pilot):
        pane = app.query_one(HamiltonianPane)
        await type_in(pilot, row(pane, "tamaños"), "[[6, 6]")
        assert app.experiment.cm["sizes"] == [[4, 4]]
        assert len(app.query(".-invalid")) == 1
        await pilot.press("f9")
        await settle(pilot)
        assert "no válido" in log_text(app)

    drive(repo, catalog, scenario)


def log_text(app):
    return "\n".join(line.text for line in app.query_one("#log").lines)


def test_build_a_network(repo, catalog):
    async def scenario(app, pilot):
        app.query_one("#configuration-tabs").active = "architecture"
        await settle(pilot)
        pane = app.query_one(ArchitecturePane)
        palette = pane.query_one("#palette", Select)
        await press(pilot, pane, "#remove")  # the root
        assert pane.template == {}
        for module in ("Sequivariant", "ViT2D", "OutputHead"):
            palette.value = module
            await press(pilot, pane, "#add")
        assert pane.template == {
            "Sequivariant": {"ViT2D": {}, "OutputHead": {}, "irrep": [0, 0]}
        }
        properties = pane.query_one(NodeProperties)
        await type_in(pilot, row(properties, "coset"), "[2, 2]")
        await choose(pilot, row(properties, "phase_mode"), "log")
        await type_in(pilot, row(properties, "coset"), "")  # back to the default
        assert pane.template["Sequivariant"]["phase_mode"] == "log"
        assert "coset" not in pane.template["Sequivariant"]
        await press(pilot, pane, "#convention")
        # config2 of the repository already has an evolution of this name
        assert app.experiment.selection == app.experiment.name == "ViT2DOH000"
        assert "ViT2D" in app.experiment.evolution["stage0"]["template"]["Sequivariant"]

    drive(repo, catalog, scenario)


def test_a_module_edits_its_storage(repo, catalog):
    async def scenario(app, pilot):
        app.query_one("#configuration-tabs").active = "architecture"
        await settle(pilot)
        pane = app.query_one(ArchitecturePane)
        pane._redraw(("Sequivariant", "OutputHead"))
        await settle(pilot)
        properties = pane.query_one(NodeProperties)
        await type_in(pilot, row(properties, "d_model"), "44")
        assert app.experiment.nn["storage"]["OutputHead"]["d_model"] == 44

    drive(repo, catalog, scenario)


def test_symmetries_and_stages(repo, catalog):
    async def scenario(app, pilot):
        app.query_one("#configuration-tabs").active = "architecture"
        await settle(pilot)
        pane, wrappers = (
            app.query_one(ArchitecturePane),
            app.experiment.nn["symm_wrapper"],
        )
        row(pane, "Z2").query_one(Switch).value = True
        await settle(pilot)
        pane.query_one("#new-wrapper", Select).value = "C4v"
        await settle(pilot)
        assert wrappers["Z2"]["on"] and next(iter(wrappers)) == "C4v"
        await press(pilot, pane, "#add-stage")
        assert list(app.experiment.evolution) == ["stage0", "stage1"]
        epochs = app.experiment.sim["schedule"]["learning_rate"]["epochs_struct"]
        assert epochs == [[[500]], [[500]]]

    drive(repo, catalog, scenario)


def test_training(repo, catalog):
    async def scenario(app, pilot):
        app.query_one("#configuration-tabs").active = "training"
        await settle(pilot)
        pane, sim = app.query_one(TrainingPane), app.experiment.sim
        await type_in(pilot, row(pane, "lr"), "exp(0.007,0.0005)")
        await type_in(pilot, row(pane, "módulos"), "0, 01")
        await press(pilot, pane, ".add-period")
        rates = sim["schedule"]["learning_rate"]
        assert rates["lr_struct"] == [[[["exp(0.007,0.0005)"]] * 2]]
        assert rates["modes_struct"] == [[[["0", "01"]] * 2]]
        option = pane.query_one(NewOption).query_one(Input)
        option.value = "on_the_fly = false"
        option.focus()
        await pilot.press("enter")
        await settle(pilot)
        assert sim["VMC"]["vmc_sr_netket"]["on_the_fly"] is False

    drive(repo, catalog, scenario)


def test_postprocessing_steps(repo, catalog):
    async def scenario(app, pilot):
        await pilot.press("f2")
        pane = app.query_one(PostprocessPane)
        await press(pilot, pane, "#preset-reeval")
        await press(pilot, pane, "#preset-table")
        await press(pilot, pane, ".step-down")
        scripts = [step["script"] for step in app.experiment.steps]
        assert scripts == ["autoplots/aplot.py", "autoplots/reeval.py"]
        await press(pilot, pane, ".step-remove")
        await type_in(pilot, row(pane, "argumentos"), "{results} --samples 64")
        assert app.experiment.steps[0]["args"] == ["{results}", "--samples", "64"]
        assert "run_pipeline.py" in str(app.query_one("#command", Static).content)

    drive(repo, catalog, scenario)


def test_the_run_window_follows_the_host(repo, catalog):
    async def scenario(app, pilot):
        await pilot.press("f3")
        form = app.query_one(RunSettingsForm)
        await type_in(pilot, row(form, "ronda"), "ronda9_0")
        await choose(pilot, row(form, "máquina"), "agustina")
        await choose(pilot, row(form, "GPU"), "h100")
        await type_in(pilot, row(form, "nodo"), "agpuh01")
        folder = app.experiment.sim["write_folder_sim"]
        assert folder.startswith("/fs/agustina/") and "/ronda9_0/" in folder
        command = str(app.query_one("#command", Static).content)
        assert command.startswith("ssh agustina: ") and "-w h100" in command
        assert "ReqNodeList=agpuh01" in command

    drive(repo, catalog, scenario)


@pytest.mark.parametrize(
    "is_valid, accepts", [(True, True), (True, False), (False, True)]
)
def test_run_validates_asks_and_submits(
    tmp_path, repo, catalog, monkeypatch, is_valid, accepts
):
    """Nothing is queued without a good dry run and a yes."""
    submitted = []

    async def validate(experiment, *_):
        return is_valid

    async def submit(experiment, *_):
        submitted.append(experiment.name)
        return "77"

    monkeypatch.setattr(launch, "validate", validate)
    monkeypatch.setattr(launch, "submit", submit)
    monkeypatch.setattr(launch, "problems", lambda *_: launch.Problems())

    async def scenario(app, pilot):
        app.repo = str(tmp_path)
        await pilot.press("f9")
        await settle(pilot)
        assert isinstance(app.screen, ConfirmScreen) == is_valid
        if is_valid:
            app.screen.query_one("#accept" if accepts else "#cancel", Button).press()
            await settle(pilot)
        assert len(submitted) == int(is_valid and accepts)

    drive(repo, catalog, scenario)


def test_a_phone_sized_terminal(repo, catalog):
    async def scenario(app, pilot):
        await pilot.press("f3")
        await settle(pilot)
        pane = app.query_one(RunPane)
        form, side = pane.query_one("#run-form"), pane.query_one("#run-side")
        assert form.region.width > 50 and side.region.y >= form.region.bottom

    drive(repo, catalog, scenario, size=(60, 40))
