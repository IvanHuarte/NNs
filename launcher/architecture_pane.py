"""Window 1, tab 2: the network of each stage, built module by module."""

from textual import on
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import Button, Collapsible, Input, Label, Select, Static, Tree

from . import architecture as arch
from .config_panes import ConfigPane
from .experiment import ExperimentError
from .fields import Entry, FieldRow, module_rows

KIND_NAMES = {"flux": "flujo", "single": "módulo"}
STAGE_OPTIONS = {
    "save_params": "guardar sus parámetros para etapas posteriores",
    "load": '[["stage0", "A", "A"]]; [] = aleatorio; stageX0 = primer origen',
    "change_attr": '{"CvT3": {"norm": "pre"}}; no se aplica en stage0',
    "symm_wrapper": '{"Z2": {"trivial_Z2": false}}; solo desde stage1',
}


class NodeProperties(VerticalScroll):
    """The options of the selected module."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.stage, self.path = "stage0", ()

    def show(self, stage, path):
        self.stage, self.path = stage, path
        self.refresh(recompose=True)

    def compose(self):
        experiment, catalog = self.app.experiment, self.app.catalog
        if not self.path:
            yield Static("Añade un módulo raíz, p. ej. Sequivariant.", classes="note")
            return
        name = arch.class_name(self.path[-1])
        yield Label(name, classes="section")
        if name in catalog.names("flux"):
            template = experiment.evolution[self.stage]["template"]
            container = arch.get_node(template, self.path)
            yield Static(f"Opciones de este nodo en {self.stage}", classes="note")
        else:
            container = experiment.nn["storage"].setdefault(name, {})
            yield Static(
                f"storage de config3: vale para todos los {name} de la red",
                classes="note",
            )
        yield from module_rows(container, catalog.fields(name))


class SymmetryWrappers(Vertical):
    """config3 symm_wrapper; the first active one is the outermost."""

    def compose(self):
        wrappers = self.app.experiment.nn["symm_wrapper"]
        yield Static("El primero activo es el más externo.", classes="note")
        for name, options in wrappers.items():
            with Horizontal(classes="with-button"):
                yield FieldRow(Entry(options, "on", name, is_bool=True, default=False))
                button = Button("↑", classes="wrapper-up small")
                button.wrapper = name
                yield button
            if options.get("on"):
                yield from module_rows(options, self.app.catalog.fields(name))
        missing = [n for n in self.app.catalog.names("symm") if n not in wrappers]
        if missing:
            yield Select(
                [(name, name) for name in missing],
                prompt="añadir envoltorio",
                id="new-wrapper",
                compact=True,
            )

    @on(FieldRow.Changed)
    def _switched(self, event):
        if event.entry.key == "on":
            self.refresh(recompose=True)

    @on(Select.Changed, "#new-wrapper")
    def _add(self, event):
        event.stop()
        if event.value is Select.NULL:
            return
        wrappers = self.app.experiment.nn["symm_wrapper"]
        entries = {event.value: {"on": True}, **wrappers}
        wrappers.clear()
        wrappers.update(entries)
        self.refresh(recompose=True)
        self.app.update_summary()

    @on(Button.Pressed, ".wrapper-up")
    def _up(self, event):
        wrappers = self.app.experiment.nn["symm_wrapper"]
        names = list(wrappers)
        index = names.index(event.button.wrapper)
        if index:
            names[index - 1], names[index] = names[index], names[index - 1]
            entries = {name: wrappers[name] for name in names}
            wrappers.clear()
            wrappers.update(entries)
            self.refresh(recompose=True)


class ArchitecturePane(ConfigPane):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.stage = "stage0"

    @property
    def template(self):
        return self.experiment.evolution[self.stage].setdefault("template", {})

    def rebuild(self):
        if self.stage not in self.experiment.evolution:
            self.stage = "stage0"
        super().rebuild()

    def compose(self):
        experiment = self.experiment
        with Horizontal(id="evolution-bar", classes="toolbar"):
            yield Select(
                [(name, name) for name in experiment.evolutions],
                value=experiment.selection,
                allow_blank=False,
                id="evolution",
                compact=True,
            )
            yield Input(
                placeholder="copiar con otro nombre (Intro)",
                id="evolution-name",
                compact=True,
            )
            yield Button("Nombre según el sector", id="convention", classes="small")
        with Horizontal(classes="toolbar"):
            yield Select(
                [(stage, stage) for stage in experiment.evolution],
                value=self.stage,
                allow_blank=False,
                id="stage",
                compact=True,
            )
            yield Button("+ etapa", id="add-stage", classes="small")
            yield Button("− última", id="remove-stage", classes="small")
        with Horizontal(id="builder"):
            with Vertical(id="tree-side"):
                yield self._tree()
                yield Select(
                    self._palette(),
                    prompt="módulo (escribe para buscar)",
                    id="palette",
                    compact=True,
                )
                with Horizontal(classes="toolbar"):
                    yield Button("Añadir", id="add", variant="success", classes="small")
                    yield Button("Sustituir", id="replace", classes="small")
                    yield Button("Borrar", id="remove", classes="small")
                    yield Button("↑", id="up", classes="small")
                    yield Button("↓", id="down", classes="small")
            yield NodeProperties(id="properties")
        with Collapsible(title="Simetrías (config3)", collapsed=False):
            yield SymmetryWrappers()
        with Collapsible(title=f"Opciones de {self.stage}"):
            stage = experiment.evolution[self.stage]
            for key, help_text in STAGE_OPTIONS.items():
                is_bool = key == "save_params"
                yield FieldRow(
                    Entry(
                        stage,
                        key,
                        help=help_text,
                        default=False if is_bool else None,
                        is_bool=is_bool,
                        is_optional=not is_bool,
                    )
                )

    def on_mount(self):
        self.call_after_refresh(self._show_selected)

    async def recompose(self):
        await super().recompose()
        self._show_selected()

    def _palette(self):
        return [
            (f"{name}  ({text})", name)
            for kind, text in KIND_NAMES.items()
            for name in self.catalog.names(kind)
        ]

    def _tree(self, selected=None):
        tree = Tree("log ψ", id="template")
        tree.show_root = False
        self._fill(tree, selected or (arch.root_key(self.template),))
        return tree

    def _fill(self, tree, selected):
        """Draw the template and put the cursor on the node at path selected."""
        tree.clear()
        nodes = {(): tree.root}
        tree.root.data = ()
        for path, _ in arch.modules_of(self.template):
            nodes[path] = nodes[path[:-1]].add(path[-1], data=path, expand=True)
        tree.root.expand_all()
        self._selected = selected if selected in nodes else ()
        if self._selected:
            self.call_after_refresh(tree.move_cursor, nodes[self._selected])

    def _show_selected(self):
        for properties in self.query(NodeProperties):
            properties.show(self.stage, self._selected)

    def _redraw(self, selected):
        self._fill(self.query_one("#template", Tree), selected)
        self._show_selected()
        self.app.update_summary()

    @on(Tree.NodeHighlighted, "#template")
    def _highlighted(self, event):
        if event.node.data and event.node.data != self._selected:
            self._selected = event.node.data
            self._show_selected()

    # ------------------------------------------------------------- modules

    def _chosen_module(self):
        name = self.query_one("#palette", Select).value
        if name is Select.NULL:
            raise arch.TemplateError("elige antes un módulo en la lista")
        return name

    def _edit(self, change):
        """Apply change() -> path to select; a refused change is only reported."""
        try:
            selected = change()
        except arch.TemplateError as exc:
            self.app.notify(str(exc), severity="warning")
            return
        self._redraw(selected)

    @on(Button.Pressed, "#add")
    def _add(self):
        def change():
            name, target = self._chosen_module(), self._selected
            is_leaf = target and arch.class_name(target[-1]) not in self.catalog.names(
                "flux"
            )
            if is_leaf:  # beside a simple module, not inside it
                target = target[:-1]
            if is_leaf and not target:
                raise arch.TemplateError("la raíz es un módulo simple: sustitúyela")
            arch.add_module(self.template, target, name, self.catalog)
            return target or (name,)

        self._edit(change)

    @on(Button.Pressed, "#replace")
    def _replace(self):
        def change():
            name = self._chosen_module()
            if not self._selected:
                raise arch.TemplateError("elige en el árbol el módulo que cambias")
            return arch.replace_module(
                self.template, self._selected, name, self.catalog
            )

        self._edit(change)

    @on(Button.Pressed, "#remove")
    def _remove(self):
        if self._selected:
            self._edit(lambda: arch.remove_module(self.template, self._selected))

    @on(Button.Pressed, "#up")
    def _up(self):
        self._move(-1)

    @on(Button.Pressed, "#down")
    def _down(self):
        self._move(1)

    def _move(self, step):
        if self._selected:
            arch.move_module(self.template, self._selected, step)
            self._redraw(self._selected)

    # ------------------------------------------------- evolutions and stages

    @on(Select.Changed, "#evolution")
    def _evolution_changed(self, event):
        if event.value != self.experiment.selection:
            self.experiment.select(event.value)
            self.stage = "stage0"
            self.app.rebuild_panes()

    def _rename(self, name):
        try:
            self.experiment.rename_selection(name)
        except ExperimentError as exc:
            self.app.notify(str(exc), severity="warning")
            return
        self.app.rebuild_panes()

    @on(Input.Submitted, "#evolution-name")
    def _name_submitted(self, event):
        self._rename(event.value.strip())

    @on(Button.Pressed, "#convention")
    def _name_by_convention(self):
        name = arch.experiment_name(
            self.experiment.evolution["stage0"]["template"],
            self.experiment.nn["symm_wrapper"],
            self.catalog,
        )
        if name is None:
            self.app.notify(
                "solo con Sequivariant(red, cabeza) e irrep", severity="warning"
            )
            return
        self._rename(name)

    @on(Select.Changed, "#stage")
    def _stage_changed(self, event):
        if event.value != self.stage:
            self.stage = event.value
            self.rebuild()

    @on(Button.Pressed, "#add-stage")
    def _add_stage(self):
        evolution = self.experiment.evolution
        self.stage = f"stage{len(evolution)}"
        evolution[self.stage] = arch.new_stage(evolution)
        self._stages_changed()

    @on(Button.Pressed, "#remove-stage")
    def _remove_stage(self):
        evolution = self.experiment.evolution
        if len(evolution) > 1:
            del evolution[f"stage{len(evolution) - 1}"]
            self.stage = f"stage{len(evolution) - 1}"
            self._stages_changed()

    def _stages_changed(self):
        self.experiment.match_schedule()
        self.app.rebuild_panes()
