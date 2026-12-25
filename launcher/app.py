"""The launcher: three windows over one Experiment."""

import copy
import os

from rich.text import Text
from textual import on, work
from textual.app import App
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import (
    Button,
    DirectoryTree,
    Footer,
    Header,
    Input,
    Label,
    RichLog,
    Static,
    TabbedContent,
    TabPane,
)

from . import architecture, launch
from .architecture_pane import ArchitecturePane
from .config_panes import (
    CallbacksPane,
    HamiltonianPane,
    SamplerPane,
    TrainingPane,
    WarmStartPane,
)
from .experiment import Experiment, ExperimentError
from .fields import FieldRow
from .help_screen import ExplainOnDoubleClick
from .hosts import HOSTS
from .job_panes import PostprocessPane, RunPane
from .navigation import (
    DIALOG_KEYS,
    LEVEL_KEYS,
    EdgeTree,
    Navigation,
    PushButton,
    TextBox,
    TextScroll,
    enter,
)
from .schedule import total_epochs
from .sweeps import n_sweep_points

WINDOWS = {
    "configuration": "Simulación",
    "postprocess": "Postprocesado",
    "run": "Run",
}
CONFIGURATION_TABS = (
    ("hamiltonian", "Hamiltoniano", HamiltonianPane),
    ("architecture", "Arquitectura", ArchitecturePane),
    ("sampler", "Muestreo", SamplerPane),
    ("training", "Entrenamiento", TrainingPane),
    ("callbacks", "Callbacks", CallbacksPane),
    ("warm-start", "Arranque", WarmStartPane),
)
ERROR, WARNING, GOOD = "bold red", "yellow", "bold green"


class ConfirmScreen(ModalScreen):
    """A question; True if accepted."""

    AUTO_FOCUS = "#cancel"  # an Enter too many launches or overwrites nothing
    BINDINGS = [("escape", "dismiss(False)", "Cancelar"), *DIALOG_KEYS]

    def __init__(self, title, text, accept):
        super().__init__()
        self._title, self._text, self._accept = title, text, accept

    def compose(self):
        with Vertical(classes="dialog"):
            yield Label(self._title, classes="section")
            with TextScroll():
                yield Static(self._text, markup=False)
            with Horizontal(classes="toolbar"):
                yield PushButton("Cancelar", id="cancel")
                yield PushButton(self._accept, id="accept", variant="success")

    @on(Button.Pressed)
    def _answer(self, event):
        self.dismiss(event.button.id == "accept")


class Folders(EdgeTree, DirectoryTree):
    def filter_paths(self, paths):
        return [p for p in paths if p.is_dir() and not p.name.startswith((".", "__"))]


class OpenScreen(ModalScreen):
    """The folder of a simulation to start from, or None."""

    BINDINGS = [("escape", "dismiss(None)", "Cancelar"), *DIALOG_KEYS]

    def __init__(self, repo):
        super().__init__()
        self._repo = repo

    def compose(self):
        with Vertical(classes="dialog"):
            yield Label("Abrir simulación", classes="section")
            yield Static(
                "Una carpeta con los cuatro JSON: una preparada aquí, la de un run "
                "(UUID_...) o pile/<JobId>.",
                classes="note",
            )
            yield TextBox(self._repo, id="folder")
            yield Folders(self._repo, id="folders")
            with Horizontal(classes="toolbar"):
                yield PushButton("Cancelar", id="cancel")
                yield PushButton("Abrir", id="accept", variant="success")

    @on(DirectoryTree.DirectorySelected)
    def _picked(self, event):
        self.query_one("#folder", Input).value = str(event.path)

    @on(Input.Submitted)
    @on(Button.Pressed, "#accept")
    def _accept(self):
        self.dismiss(self.query_one("#folder", Input).value)

    @on(Button.Pressed, "#cancel")
    def _cancel(self):
        self.dismiss(None)


class LauncherApp(Navigation, ExplainOnDoubleClick, App):
    TITLE = "Hydra · lanzador de simulaciones"
    CSS_PATH = "app.tcss"
    HORIZONTAL_BREAKPOINTS = [(0, "-narrow"), (100, "-wide")]
    BINDINGS = [
        *LEVEL_KEYS,
        ("f1", "window('configuration')", "Simulación"),
        ("f2", "window('postprocess')", "Postprocesado"),
        ("f3", "window('run')", "Run"),
        ("ctrl+o", "open", "Abrir"),
        ("ctrl+s", "save", "Guardar"),
        ("f4", "explain", "¿Qué es?"),
        ("f5", "validate", "Validar"),
        ("f9", "launch", "RUN"),
        ("ctrl+q", "quit", "Salir"),
    ]

    def __init__(self, repo, catalog, python, folder=None):
        super().__init__()
        self.repo, self.catalog, self.python = repo, catalog, python
        self.experiment = Experiment.load(folder or repo)
        self.experiment.update_results_folder()
        self._own_folders = {self._folder_of(self.experiment)} if folder else set()

    def compose(self):
        yield Header()
        with TabbedContent(id="windows"):
            with TabPane(WINDOWS["configuration"], id="configuration"):
                with TabbedContent(id="configuration-tabs"):
                    for tab, title, pane in CONFIGURATION_TABS:
                        with TabPane(title, id=tab):
                            yield pane()
            with TabPane(WINDOWS["postprocess"], id="postprocess"):
                yield PostprocessPane()
            with TabPane(WINDOWS["run"], id="run-window"):
                yield RunPane()
        yield Static(id="summary", markup=False)
        yield Footer()

    def on_mount(self):
        self.update_summary()

    # ------------------------------------------------------------- display

    def action_window(self, name):
        window = "run-window" if name == "run" else name
        self.query_one("#windows", TabbedContent).active = window
        self.call_after_refresh(self._focus_window)

    def _focus_window(self):
        """Put the focus in the window just shown, as Enter in its bar does."""
        enter(self.query_one("#windows", TabbedContent).active_pane)

    def rebuild_panes(self):
        """Draw every window again from the experiment."""
        self.experiment.update_results_folder()
        for *_, pane in CONFIGURATION_TABS:
            self.query_one(pane).rebuild()
        self.query_one(PostprocessPane).rebuild()
        self.query_one(RunPane).rebuild()
        self.update_summary()

    @on(FieldRow.Changed)
    def update_summary(self):
        self.query_one("#summary", Static).update(describe(self.experiment))
        self.query_one(RunPane).update_command()

    def _log(self, line, style=""):
        self.query_one("#log", RichLog).write(Text(line, style=style))

    # --------------------------------------------------------------- files

    def _folder_of(self, experiment):
        return os.path.join(self.repo, experiment.relative_folder)

    @work
    async def action_open(self):
        folder = await self.push_screen_wait(OpenScreen(self.repo))
        if folder is None:
            return
        try:
            experiment = Experiment.load(folder)
        except ExperimentError as exc:
            self.notify(str(exc), severity="error")
            return
        experiment.update_results_folder()
        self.experiment = experiment
        if os.path.abspath(folder) == self._folder_of(experiment):
            self._own_folders.add(self._folder_of(experiment))
        self.rebuild_panes()
        self.notify(f"abierta: {experiment.name}")

    async def _write(self, experiment):
        """Paths of the written configs; None if it is refused."""
        folder = self._folder_of(experiment)
        if os.path.exists(folder) and folder not in self._own_folders:
            question = ConfirmScreen(
                "Ya existe una simulación con ese nombre", folder, "Sobrescribir"
            )
            if not await self.push_screen_wait(question):
                return None
        paths = experiment.write(self.repo)
        self._own_folders.add(folder)
        self._log(f"Guardada en {folder}")
        return paths

    # ----------------------------------------------------- validate and run

    @on(Button.Pressed, "#save")
    def action_save(self):
        self._start("save")

    @on(Button.Pressed, "#validate")
    def action_validate(self):
        self._start("validate")

    @on(Button.Pressed, "#run")
    def action_launch(self):
        self._start("launch")

    @on(Button.Pressed, "#stop")
    def _stop(self):
        self.workers.cancel_group(self, "job")

    def _start(self, goal):
        if any(w.group == "job" and not w.is_finished for w in self.workers):
            self.notify("ya hay una validación o un lanzamiento en marcha")
            return
        windows = self.query_one("#windows", TabbedContent)
        if windows.active != "run-window":
            windows.active = "run-window"
            self.call_after_refresh(self.query_one("#log").focus)
        self._job(goal)

    @work(group="job")
    async def _job(self, goal):
        """Save, validate and queue the simulation, up to the goal."""
        self.query_one("#log", RichLog).clear()
        stop = self.query_one("#stop", Button)
        stop.disabled = False
        try:
            # A copy: what is validated is what runs, whatever is edited meanwhile
            await self._prepare(copy.deepcopy(self.experiment), goal)
        except (launch.LaunchError, ExperimentError, OSError) as exc:
            self._log(f"ERROR  {exc}", ERROR)
        finally:
            stop.disabled = True

    async def _prepare(self, experiment, goal):
        if len(self.query(".-invalid")):
            self._log("ERROR  hay campos con un valor no válido (en rojo)", ERROR)
            return
        if goal == "save":
            await self._write(experiment)
            return
        found = launch.problems(experiment, self.catalog, self.repo)
        for line in found.warnings:
            self._log(f"AVISO  {line}", WARNING)
        for line in found.errors:
            self._log(f"ERROR  {line}", ERROR)
        if found.errors:
            return
        paths = await self._write(experiment)
        if paths is None:
            return
        if goal == "launch":
            await launch.check_host(experiment, self.repo, self._log)
        self._log("Montaje en seco en CPU (validate_configs.py)...")
        if not await launch.validate(
            experiment, paths, self.repo, self.python, self._log
        ):
            self._log("✗ La simulación no está bien montada: no se lanza", ERROR)
            return
        self._log("✓ La simulación se monta sin errores", GOOD)
        if goal == "launch":
            await self._submit(experiment, found.warnings)

    async def _submit(self, experiment, warnings):
        text = "\n\n".join(
            [
                describe(experiment),
                f"Resultados: {experiment.sim['write_folder_sim']}",
                *(f"AVISO: {line}" for line in warnings),
                launch.pile_line(experiment),
            ]
        )
        host = HOSTS[experiment.run.host].label
        question = ConfirmScreen(f"¿Lanzar en {host}?", text, "▶ Lanzar")
        if not await self.push_screen_wait(question):
            self._log("No lanzada", WARNING)
            return
        job_id = await launch.submit(experiment, self.repo, self._log)
        self._log(f"✓ En cola en {host}: JobId {job_id}", GOOD)
        self.notify(f"JobId {job_id} en {host}")


def describe(experiment):
    """One line: what runs, for how long and where."""
    sizes = experiment.cm["sizes"]
    sizes_text = ", ".join(
        "x".join(map(str, size)) if isinstance(size, list) else str(size)
        for size in (sizes if isinstance(sizes, list) else [sizes])
    )
    network = " → ".join(
        architecture.summary(stage.get("template", {}))
        for stage in experiment.evolution.values()
    )
    parts = [
        f"{experiment.cm['CM']['selection']} {sizes_text}",
        f"{n_sweep_points(experiment.cm)} punto(s) por tamaño",
        f"{experiment.selection}: {network}",
        f"{total_epochs(experiment.sim['schedule'])} épocas",
        f"{len(experiment.steps)} paso(s) después",
        f"{HOSTS[experiment.run.host].label} × {experiment.run.n_gpus}",
    ]
    return " · ".join(parts)
