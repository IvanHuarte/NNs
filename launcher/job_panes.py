"""Window 2 (post-processing) and window 3 (run)."""

from textual import on
from textual.containers import Horizontal, Vertical
from textual.widgets import Button, Label, Static

from .config_panes import ConfigPane
from .fields import ARGUMENTS, TEXT, Entry, FieldRow
from .hosts import HOSTS, adapt_to_host, pin_node_line
from .launch import pile_line
from .navigation import LogView, PushButton, TextScroll
from .postprocess import PRESETS


class PostprocessPane(ConfigPane):
    def compose(self):
        yield Label("Pasos después de la simulación", classes="section")
        yield Static(
            "Se ejecutan en orden, en el mismo trabajo y la misma GPU, sobre los runs "
            "que terminen. Argumentos: {run} = carpeta del run, {results} = su JSON de "
            "resultados, {write_folder} = carpeta de resultados del trabajo.",
            classes="note",
            markup=False,
        )
        steps = self.experiment.steps
        for index, step in enumerate(steps):
            with Vertical(classes="step"):
                with Horizontal(classes="toolbar"):
                    yield Label(
                        f"{index + 1}. {_step_label(step)}", classes="step-name"
                    )
                    for text, action in (("↑", "up"), ("↓", "down"), ("✕", "remove")):
                        button = PushButton(text, classes=f"step-{action} small")
                        button.step = index
                        yield button
                yield FieldRow(
                    Entry(
                        step,
                        "script",
                        help="ruta desde el repositorio",
                        codec=TEXT,
                        topic="step.script",
                    )
                )
                yield FieldRow(
                    Entry(
                        step, "args", "argumentos", codec=ARGUMENTS, topic="step.args"
                    )
                )
                yield FieldRow(
                    Entry(
                        step,
                        "each",
                        "se ejecuta",
                        choices=("run", "once"),
                        names={"run": "una vez por run", "once": "una vez al final"},
                        topic="step.each",
                    )
                )
        yield Label("Añadir paso", classes="section")
        for key, preset in PRESETS.items():
            with Horizontal(classes="preset"):
                yield PushButton(
                    f"+ {preset.label}", id=f"preset-{key}", classes="small"
                )
                yield Label(
                    preset.description, classes=f"field-help preset-{key}", markup=False
                )

    @on(Button.Pressed)
    def _pressed(self, event):
        steps = self.experiment.steps
        button = event.button
        if button.id and button.id.startswith("preset-"):
            steps.append(PRESETS[button.id.removeprefix("preset-")].step())
        elif button.has_class("step-remove"):
            del steps[button.step]
        else:
            other = button.step + (1 if button.has_class("step-down") else -1)
            if not 0 <= other < len(steps):
                return
            steps[button.step], steps[other] = steps[other], steps[button.step]
        self.changed()


def _step_label(step):
    for preset in PRESETS.values():
        if preset.script and preset.script == step["script"]:
            if list(preset.args[:1]) == step["args"][:1]:
                return preset.label
    return step["script"] or "script propio"


def _entry(container, key, *args, **options):
    return Entry(container, key, *args, topic=f"run.{key}", **options)


class RunSettingsForm(ConfigPane):
    def compose(self):
        experiment = self.experiment
        settings, host = experiment.run, HOSTS[experiment.run.host]
        values = vars(settings)
        yield Label("Dónde", classes="section")
        yield FieldRow(
            _entry(
                values,
                "host",
                "máquina",
                choices=tuple(HOSTS),
                names={key: h.label for key, h in HOSTS.items()},
            )
        )
        if host.gpu_types:
            yield FieldRow(_entry(values, "gpu_type", "GPU", choices=host.gpu_types))
        yield FieldRow(_entry(values, "n_gpus", "nº de GPUs", f"1-{host.max_gpus}"))
        yield FieldRow(
            _entry(
                values,
                "partition",
                "partición",
                host.note,
                choices=("", *host.partitions),
                names={"": "la de pile por defecto"},
            )
        )
        if host.is_remote:
            yield FieldRow(
                _entry(values, "node", "nodo", "vacío: cualquiera", codec=TEXT)
            )
        if host.has_time:
            yield FieldRow(
                _entry(
                    values,
                    "time_limit",
                    "tiempo",
                    "D-HH:MM:SS; vacío: el máximo de la partición",
                    codec=TEXT,
                )
            )
        yield FieldRow(
            _entry(
                values,
                "after_job",
                "depende de",
                "JobId (afterany); vacío: de ninguno",
                codec=TEXT,
            )
        )
        yield Label("Nombre y resultados", classes="section")
        names = vars(experiment)
        yield FieldRow(_entry(names, "round_name", "ronda", codec=TEXT))
        yield FieldRow(_entry(names, "name", "nombre", codec=TEXT))
        yield FieldRow(
            _entry(values, "default_results", "carpeta estándar", "raíz/ronda/nombre/")
        )
        if settings.default_results:
            yield Static(
                f"→ {experiment.sim['write_folder_sim']}",
                id="results-folder",
                markup=False,
            )
        else:
            yield FieldRow(
                Entry(experiment.sim, "write_folder_sim", "resultados en", codec=TEXT)
            )

    @on(FieldRow.Changed)
    def _setting_changed(self, event):
        experiment, key = self.experiment, event.entry.key
        if key == "host":
            adapt_to_host(experiment.run)
        experiment.update_results_folder()
        if key in ("host", "default_results"):
            self.rebuild()
        for label in self.query("#results-folder").results(Static):
            label.update(f"→ {experiment.sim['write_folder_sim']}")


class RunPane(Horizontal):
    def compose(self):
        yield RunSettingsForm(id="run-form")
        with Vertical(id="run-side"):
            yield Label("Comando", classes="section")
            with TextScroll(id="command-box"):
                yield Static(id="command", markup=False)
            with Horizontal(classes="toolbar"):
                yield PushButton("Guardar", id="save")
                yield PushButton("Validar", id="validate")
                yield PushButton("▶ RUN", id="run", variant="success")
                yield PushButton("Parar", id="stop", disabled=True)
            yield LogView(id="log", wrap=True, max_lines=5000)

    def rebuild(self):
        self.query_one(RunSettingsForm).rebuild()

    def update_command(self):
        experiment = self.app.experiment
        text = pile_line(experiment)
        if experiment.run.node:
            text += f"\n{pin_node_line('<JobId>', experiment.run.node)}"
        host = HOSTS[experiment.run.host]
        place = f"ssh {host.key}: " if host.is_remote else ""
        self.query_one("#command", Static).update(place + text)
