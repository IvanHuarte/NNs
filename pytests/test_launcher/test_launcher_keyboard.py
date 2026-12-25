"""The launcher without a mouse (only key presses) and with nothing but clicks."""

import pytest

pytest.importorskip("textual")

from driving import drive, row, settle  # noqa: E402
from textual.widgets import Button, Input, Select, TabPane, Tabs, Tree  # noqa: E402

from launcher import launch  # noqa: E402
from launcher.app import ConfirmScreen, OpenScreen  # noqa: E402
from launcher.architecture_pane import ArchitecturePane, NodeProperties  # noqa: E402
from launcher.navigation import (
    DOUBLE_CLICK_S,
    LogView,
    SelectOverlay,
    neighbour,
)  # noqa: E402

WINDOWS_BAR, CONFIGURATION_BAR = "windows", "configuration-tabs"


def bar_with_focus(app):
    """Id of the TabbedContent whose bar has the focus, or None."""
    focused = app.focused
    return focused.parent.id if isinstance(focused, Tabs) else None


def focused_label(app):
    entry = getattr(app.focused.parent, "entry", None)
    return entry and (entry.label or entry.key)


async def keys(pilot, *names):
    for name in names:
        await pilot.press(name)
        await settle(pilot)


async def move_to(pilot, app, key, is_there, limit=60):
    """Press an arrow until the focus is there."""
    for _ in range(limit):
        if is_there():
            return
        await keys(pilot, key)
    raise AssertionError(f"{key} never gets there; it ends at {app.focused}")


def test_enter_goes_down_and_escape_goes_up(repo, catalog):
    async def scenario(app, pilot):
        assert bar_with_focus(app) == WINDOWS_BAR
        await keys(pilot, "enter")
        assert bar_with_focus(app) == CONFIGURATION_BAR
        await keys(pilot, "enter")
        assert focused_label(app) == "modelo"
        await keys(pilot, "enter")
        assert isinstance(app.focused, SelectOverlay)
        await keys(pilot, "escape")
        assert focused_label(app) == "modelo"
        await keys(pilot, "escape")
        assert bar_with_focus(app) == CONFIGURATION_BAR
        await keys(pilot, "escape")
        assert bar_with_focus(app) == WINDOWS_BAR
        await keys(pilot, "escape")
        assert bar_with_focus(app) == WINDOWS_BAR

    drive(repo, catalog, scenario)


def test_the_module_options_are_a_level_below_the_tree(repo, catalog):
    async def scenario(app, pilot):
        await keys(pilot, "enter", "right", "enter")
        assert app.query_one("#configuration-tabs").active == "architecture"
        await move_to(pilot, app, "down", lambda: isinstance(app.focused, Tree))
        await keys(pilot, "enter")
        assert app.query_one(NodeProperties) in app.focused.ancestors
        await keys(pilot, "escape")
        assert app.focused.id == "template"
        await keys(pilot, "escape")
        assert bar_with_focus(app) == CONFIGURATION_BAR

    drive(repo, catalog, scenario)


@pytest.mark.parametrize("size", [(140, 50), (60, 40)])
@pytest.mark.parametrize("window", ["f1", "f2", "f3"])
def test_the_arrows_reach_every_control(repo, catalog, window, size):
    """Following the four arrows from any control visits what Tab visits."""

    async def scenario(app, pilot):
        await keys(pilot, window)
        tabs = 6 if window == "f1" else 1
        for tab in range(tabs):
            if window == "f1":
                await keys(pilot, "enter")
            pane = next(w for w in app.focused.ancestors if isinstance(w, TabPane))
            assert_connected(app, pane)
            if window == "f1":
                await keys(pilot, "escape", "right")

    drive(repo, catalog, scenario, size)


def assert_connected(app, pane):
    controls = [w for w in app.screen.focus_chain if pane in w.ancestors]
    seen, pending = {controls[0]}, [controls[0]]
    while pending:
        control = pending.pop()
        for direction in ("up", "down", "left", "right"):
            target = neighbour(control, direction)
            if target is not None and target not in seen:
                seen.add(target)
                pending.append(target)
    assert not [c for c in controls if c not in seen]


def test_the_focus_survives_a_change_of_structure(repo, catalog):
    async def scenario(app, pilot):
        await keys(pilot, "enter", "enter", "down")
        parameter = focused_label(app)
        await keys(pilot, "right")
        assert str(app.focused.label) == "Barrer"
        await keys(pilot, "enter")
        assert isinstance(app.focused, Button) and app.focused.is_attached
        await keys(pilot, "left")
        assert focused_label(app) == parameter
        # A model chosen in the list: the pane is drawn again
        await keys(pilot, "up", "enter", "down", "enter")
        assert focused_label(app) == "modelo" and app.focused.is_attached
        assert app.experiment.cm["CM"]["selection"] != "J1J2Square"

    drive(repo, catalog, scenario)


def test_enter_in_a_box_goes_on_unless_it_is_wrong(repo, catalog):
    async def scenario(app, pilot):
        await keys(pilot, "enter", "enter")
        await move_to(pilot, app, "down", lambda: focused_label(app) == "tamaños")
        await keys(pilot, *"[[", "enter")
        assert focused_label(app) == "tamaños"
        await keys(pilot, "home", "ctrl+k", *"[[6,6]]", "enter")
        assert app.experiment.cm["sizes"] == [[6, 6]]
        assert focused_label(app) == "contorno"

    drive(repo, catalog, scenario)


def test_build_a_network_with_the_keyboard(repo, catalog):
    async def scenario(app, pilot):
        pane = app.query_one(ArchitecturePane)
        await keys(pilot, "enter", "right", "enter")
        await move_to(pilot, app, "down", lambda: isinstance(app.focused, Tree))
        await keys(pilot, "delete")
        assert pane.template == {}
        await keys(pilot, "a", "escape")
        assert pane.template == {}
        for module in ("Sequivariant", "ViT2D", "OutputHead"):
            await keys(pilot, "a", *module, "enter")
            assert app.focused.id == "template"
        assert list(pane.template["Sequivariant"])[:2] == ["ViT2D", "OutputHead"]
        await keys(pilot, "down", "s", *"CvT3", "enter")
        assert list(pane.template["Sequivariant"])[:2] == ["CvT3", "OutputHead"]
        await keys(pilot, "shift+down")
        assert list(pane.template["Sequivariant"])[:2] == ["OutputHead", "CvT3"]

    drive(repo, catalog, scenario)


def test_postprocessing_with_the_keyboard(repo, catalog):
    async def scenario(app, pilot):
        await keys(pilot, "f2", "enter", "up")
        assert len(app.experiment.steps) == 1
        assert focused_label(app) == "se ejecuta"
        await move_to(pilot, app, "up", lambda: isinstance(app.focused, Button))
        await move_to(pilot, app, "right", lambda: str(app.focused.label) == "✕")
        await keys(pilot, "enter")
        assert app.experiment.steps == []
        assert app.focused.is_attached
        await keys(pilot, "escape")
        assert bar_with_focus(app) == WINDOWS_BAR

    drive(repo, catalog, scenario)


def test_launch_with_the_keyboard(tmp_path, repo, catalog, monkeypatch):
    """Cancel has the focus: one Enter too many does not launch."""
    submitted = []

    async def validate(*_):
        return True

    async def submit(experiment, *_):
        submitted.append(experiment.name)
        return "77"

    monkeypatch.setattr(launch, "validate", validate)
    monkeypatch.setattr(launch, "submit", submit)
    monkeypatch.setattr(launch, "problems", lambda *_: launch.Problems())

    async def scenario(app, pilot):
        app.repo = str(tmp_path)
        for answer, n_jobs in (
            (("enter",), 0),
            (("escape",), 0),
            (("right", "enter"), 1),
        ):
            await keys(pilot, "f9")
            assert isinstance(app.screen, ConfirmScreen)
            await keys(pilot, *answer)
            assert not isinstance(app.screen, ConfirmScreen)
            assert len(submitted) == n_jobs
        assert isinstance(app.focused, LogView)

    drive(repo, catalog, scenario)


def test_open_dialog_with_the_keyboard(repo, catalog):
    async def scenario(app, pilot):
        await keys(pilot, "ctrl+o")
        assert isinstance(app.screen, OpenScreen)
        assert isinstance(app.focused, Input)
        await keys(pilot, "down")
        assert isinstance(app.focused, Tree)
        await keys(pilot, "escape")
        assert not isinstance(app.screen, OpenScreen)

    drive(repo, catalog, scenario)


def test_the_mouse_alone(repo, catalog):
    async def scenario(app, pilot):
        async def click(widget, **where):
            widget.scroll_visible(animate=False)
            await settle(pilot)
            await pilot.click(widget, **where)
            await pilot.pause(1.5 * DOUBLE_CLICK_S)  # it could be a double click
            await settle(pilot)

        def tab(tabbed, pane):
            return app.query_one(tabbed).get_tab(pane)

        await click(tab("#configuration-tabs", "architecture"))
        await click(app.query_one("#template"), offset=(8, 2))
        pane, shown = app.query_one(ArchitecturePane), app.query_one(NodeProperties)
        removed = shown.path
        assert len(removed) == 2
        await click(app.query_one("#remove"))
        assert removed[-1] not in pane.template[removed[0]]
        await click(app.query_one("#add"))
        await click(app.screen.query_one("#modules"), offset=(4, 2))
        await click(app.screen.query_one("#accept"))
        assert len(app.screen_stack) == 1
        await click(row(pane, "Z2").query_one("Switch"))
        assert app.experiment.nn["symm_wrapper"]["Z2"]["on"]
        await click(tab("#windows", "run-window"))
        field = row(app.query_one("#run-form"), "máquina").query_one(Select)
        await click(field)
        assert field.expanded
        await click(app.focused, offset=(6, 3))
        assert app.experiment.run.host != "local"

    drive(repo, catalog, scenario)
