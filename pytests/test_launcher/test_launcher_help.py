"""Everything in the launcher explains itself on a double click or with F4."""

import pytest

pytest.importorskip("textual")

from driving import drive, row, settle  # noqa: E402
from textual import events  # noqa: E402
from textual.widgets import Button, Input, Label, Select, Switch, Tab  # noqa: E402

from launcher.architecture_pane import (  # noqa: E402
    ArchitecturePane,
    ModuleScreen,
    NodeProperties,
)
from launcher.config_panes import CALLBACKS  # noqa: E402
from launcher.fields import FieldRow  # noqa: E402
from launcher.help import (  # noqa: E402
    NOT_WRITTEN,
    TEXTS,
    explain,
    explain_module,
    find_option,
)
from launcher.help_screen import HelpScreen  # noqa: E402
from launcher.hosts import HOSTS  # noqa: E402
from launcher.navigation import DOUBLE_CLICK_S  # noqa: E402

CONTAINERS = ("configuration", "postprocess", "run-window", "hamiltonian")
CONTAINERS += ("architecture", "sampler", "training", "callbacks", "warm-start")


def test_every_module_and_option_of_the_code_is_explained(catalog):
    missing = [name for name in catalog.modules if name not in TEXTS["modules"]]
    for name in catalog.modules:
        for field in catalog.fields(name):
            if not find_option(f"{name}.{field['name']}"):
                missing.append(f"{name}.{field['name']}")
    for model, parameters in catalog.models.items():
        missing += [f"{model}.{p}" for p in parameters if not find_option(p)]
    assert not missing, f"write them in launcher/help.toml: {missing}"


def test_no_text_is_left_from_a_module_that_is_gone(catalog):
    assert not [name for name in TEXTS["modules"] if name not in catalog.modules]


def unexplained(app):
    """Controls and headings with no text of their own."""
    general = [TEXTS["places"][name][0] for name in CONTAINERS]
    found = []
    for widget in app.query("*"):
        is_heading = isinstance(widget, Label) and widget.has_class("section")
        if is_heading and app.query_one(NodeProperties) in widget.ancestors:
            continue  # the name of a module: tested with the catalog
        is_own = isinstance(widget, FieldRow | Button | Tab | Select | Input)
        if not (is_own or is_heading):
            continue
        told = explain(widget)
        is_general = told is None or (
            told.what in general and not isinstance(widget, Tab)
        )
        if is_general or told.what == NOT_WRITTEN[0]:
            found.append(widget)
    return found


def test_every_control_is_explained(repo, catalog):
    async def scenario(app, pilot):
        experiment = app.experiment
        for name in CALLBACKS:
            experiment.sim["callback"][name] = True
        experiment.nn["symm_wrapper"] = {
            name: {"on": True} for name in catalog.names("symm")[1:]
        }
        app.query_one("#postprocess Button").press()
        for sampler, driver, model, host in zip(
            ("metropolis", "nkARSampler") * 3,
            ("vmc_sr_netket", "vmc_netket") * 3,
            catalog.models,
            [*HOSTS, "local", "local"],
            strict=True,
        ):
            experiment.sim["sampler"]["selection"] = sampler
            experiment.sim["VMC"]["selection"] = driver
            block = experiment.cm["CM"].setdefault(model, {})
            block |= {name: 1.0 for name in catalog.models[model]}
            experiment.cm["CM"]["selection"] = model
            experiment.run.host = host
            app.rebuild_panes()
            await settle(pilot)
            assert not unexplained(app)

    drive(repo, catalog, scenario)


async def mouse(app, pilot, widget, times, offset=(1, 0)):
    """Real presses and releases, which is what the terminal sends."""
    x, y = widget.region.offset + offset
    for _ in range(times):
        for event in (events.MouseDown, events.MouseUp):
            app.post_message(event(None, x, y, 0, 0, 1, False, False, False, x, y))
    await settle(pilot)


async def close_help(app, pilot):
    assert isinstance(app.screen, HelpScreen)
    title = app.screen.explanation.title
    await pilot.press("escape")
    await settle(pilot)
    assert not isinstance(app.screen, HelpScreen)
    return title


def test_a_double_click_explains_and_changes_nothing(repo, catalog):
    async def scenario(app, pilot):
        app.query_one("#configuration-tabs").active = "architecture"
        await settle(pilot)
        pane = app.query_one(ArchitecturePane)
        before = str(app.experiment.documents())
        await mouse(app, pilot, app.query_one("#remove"), times=2)
        assert await close_help(app, pilot) == "Borrar"
        await mouse(app, pilot, app.query_one("#template"), 2, offset=(6, 1))
        assert await close_help(app, pilot) == "Sequivariant"
        await mouse(app, pilot, app.query_one("#evolution"), times=2)
        assert await close_help(app, pilot) == "Red"
        assert not app.query_one("#evolution", Select).expanded
        z2 = row(pane, "Z2")
        z2.scroll_visible(animate=False)
        await settle(pilot)
        for part in (z2.query_one(Label), z2.query_one(Switch)):
            await mouse(app, pilot, part, times=2)
            assert await close_help(app, pilot) == "Z2"
        await pilot.pause(2 * DOUBLE_CLICK_S)
        assert str(app.experiment.documents()) == before
        await mouse(app, pilot, app.query("Tab").first(), times=2)
        assert await close_help(app, pilot) == "Simulación"

    drive(repo, catalog, scenario)


def test_one_click_acts_and_two_slow_ones_do_not_explain(repo, catalog):
    async def scenario(app, pilot):
        app.query_one("#configuration-tabs").active = "architecture"
        await settle(pilot)
        for n_stages in (2, 3):
            await mouse(app, pilot, app.query_one("#add-stage"), times=1)
            await pilot.pause(2 * DOUBLE_CLICK_S)
            await settle(pilot)
            assert len(app.experiment.evolution) == n_stages
            assert not isinstance(app.screen, HelpScreen)

    drive(repo, catalog, scenario)


def test_f4_explains_the_focus_with_its_value(repo, catalog):
    async def scenario(app, pilot):
        await pilot.press("enter", "enter")
        await settle(pilot)
        await pilot.press("f4")
        await settle(pilot)
        facts = " ".join(app.screen.explanation.facts)
        assert "J1J2Square" in facts and "SSMSquare" in facts
        assert await close_help(app, pilot) == "modelo"
        await pilot.press("ctrl+o")
        await settle(pilot)
        await pilot.press("f4")
        await settle(pilot)
        assert await close_help(app, pilot) == "Carpeta"

    drive(repo, catalog, scenario)


def test_the_list_of_modules_tells_what_each_one_is(repo, catalog):
    async def scenario(app, pilot):
        app.query_one("#configuration-tabs").active = "architecture"
        await settle(pilot)
        app.query_one(ArchitecturePane).action_add_module()
        await settle(pilot)
        await pilot.press(*"CTWF")
        await settle(pilot)
        shown = str(app.screen.query_one("#module-help").content)
        assert explain_module("CTWF").what in shown
        await mouse(app, pilot, app.screen.query_one("#modules"), 1, offset=(4, 1))
        assert isinstance(app.screen, ModuleScreen)  # a click does not choose

    drive(repo, catalog, scenario)


def test_symmetry_options_are_indented_and_stages_do_not_save(repo, catalog):
    async def scenario(app, pilot):
        app.query_one("#configuration-tabs").active = "architecture"
        app.experiment.nn["symm_wrapper"]["Z2"]["on"] = True
        app.rebuild_panes()
        await settle(pilot)
        pane = app.query_one(ArchitecturePane)
        option, wrapper = row(pane, "trivial_Z2"), row(pane, "Z2")
        assert option.region.x > wrapper.region.x
        assert not [r for r in pane.query(FieldRow) if r.entry.key == "save_params"]
        pane._add_stage()
        assert "save_params" not in app.experiment.evolution["stage1"]

    drive(repo, catalog, scenario)
