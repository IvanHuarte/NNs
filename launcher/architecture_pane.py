"""Window 1, tab 2: the network of each stage, built module by module."""

from textual import on
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import (
    Button,
    Collapsible,
    Input,
    Label,
    OptionList,
    Select,
    Static,
    Tree,
)
from textual.widgets.option_list import Option

from . import architecture as arch
from .config_panes import ConfigPane
from .experiment import ExperimentError
from .fields import Entry, FieldRow, module_rows
from .help import explain_module
from .help_screen import explanation_text
from .navigation import (
    Choice,
    EdgeTree,
    Form,
    PushButton,
    TextBox,
    enter,
    recompose_in_place,
)

KIND_NAMES = {"flux": "flujo", "single": "módulo"}
STAGE_OPTIONS = {
    "load": '[["stage0", "A", "A"]]; [] = aleatorio; stageX0 = primer origen',
    "change_attr": '{"CvT3": {"norm": "pre"}}; no se aplica en stage0',
    "symm_wrapper": '{"Z2": {"trivial_Z2": false}}; solo desde stage1',
}


class ModuleList(OptionList):
    """The modules; a click shows what one is, without choosing it."""

    def _on_click(self, event):
        event.prevent_default()
        if (option := event.style.meta.get("option")) is not None:
            self.highlighted = option


class ModuleScreen(ModalScreen):
    """The name of a module chosen in a list that is filtered by typing, or None."""

    BINDINGS = [
        Binding("escape", "dismiss(None)", "Cancelar"),
        Binding("f4", "app.explain", "¿Qué es?"),
        Binding("up", "highlight('up')", show=False),
        Binding("down", "highlight('down')", show=False),
    ]

    def __init__(self, title, modules):
        super().__init__()
        self._title, self._modules = title, modules  # (text, name) pairs

    def compose(self):
        with Vertical(classes="dialog"):
            yield Label(self._title, classes="section")
            yield Input(placeholder="escribe para filtrar", id="filter")
            names = ModuleList(id="modules")
            names.can_focus = False  # the box keeps the focus: type, arrows, Enter
            yield names
            yield Static(id="module-help")
            with Horizontal(classes="toolbar"):
                yield PushButton("Cancelar", id="cancel")
                yield PushButton("Elegir", id="accept", variant="success")

    def on_mount(self):
        self._show("")

    def _show(self, text):
        names = self.query_one(OptionList)
        names.clear_options()
        text = text.lower()
        found = [pair for pair in self._modules if text in pair[0].lower()]
        found.sort(key=lambda pair: not pair[1].lower().startswith(text))
        names.add_options(Option(shown, id=name) for shown, name in found)
        names.action_first()

    @on(Input.Changed)
    def _filter(self, event):
        self._show(event.value.strip())

    def action_highlight(self, direction):
        getattr(self.query_one(OptionList), f"action_cursor_{direction}")()

    @on(OptionList.OptionHighlighted)
    def _explain(self, event):
        text = explanation_text(explain_module(event.option_id))
        self.query_one("#module-help", Static).update(text)

    @on(Input.Submitted)
    @on(Button.Pressed, "#accept")
    def _accept(self):
        self.query_one(OptionList).action_select()

    @on(OptionList.OptionSelected)
    def _selected(self, event):
        self.dismiss(event.option_id)

    @on(Button.Pressed, "#cancel")
    def _cancel(self):
        self.dismiss(None)


class TemplateTree(EdgeTree, Tree):
    """The template; Enter goes to the options of the module under the cursor."""

    BINDINGS = [
        Binding("enter", "open_module", show=False),
        Binding("a", "pane('add_module')", "Añadir"),
        Binding("s", "pane('replace_module')", "Sustituir"),
        Binding("delete", "pane('remove_module')", "Borrar"),
        Binding("shift+up", "pane('module_up')", "Subir"),
        Binding("shift+down", "pane('module_down')", "Bajar"),
    ]

    def action_pane(self, name):
        pane = next(w for w in self.ancestors if isinstance(w, ArchitecturePane))
        getattr(pane, f"action_{name}")()

    def action_open_module(self):
        enter(self.screen.query_one(NodeProperties))


class NodeProperties(Form):
    """The options of the selected module."""

    PARENT = "#template"  # where Escape goes back to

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
        yield from module_rows(name, container, catalog.fields(name))


class SymmetryWrappers(Vertical):
    """config3 symm_wrapper; the first active one is the outermost."""

    async def recompose(self):
        await recompose_in_place(self, super().recompose)

    def compose(self):
        wrappers = self.app.experiment.nn["symm_wrapper"]
        yield Static("El primero activo es el más externo.", classes="note")
        for name, options in wrappers.items():
            with Horizontal(classes="with-button"):
                yield FieldRow(
                    Entry(options, "on", name, is_bool=True, default=False, topic=name)
                )
                button = PushButton("↑", classes="wrapper-up small")
                button.wrapper = name
                yield button
            if options.get("on"):
                with Vertical(classes="wrapper-options"):
                    fields = self.app.catalog.fields(name)
                    yield from module_rows(name, options, fields)
        missing = [n for n in self.app.catalog.names("symm") if n not in wrappers]
        if missing:
            yield Choice(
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
            yield Choice(
                [(name, name) for name in experiment.evolutions],
                value=experiment.selection,
                allow_blank=False,
                id="evolution",
                compact=True,
            )
            yield TextBox(
                placeholder="copiar con otro nombre (Intro)",
                id="evolution-name",
                compact=True,
            )
            yield PushButton("Nombre según el sector", id="convention", classes="small")
        with Horizontal(classes="toolbar"):
            yield Choice(
                [(stage, stage) for stage in experiment.evolution],
                value=self.stage,
                allow_blank=False,
                id="stage",
                compact=True,
            )
            yield PushButton("+ etapa", id="add-stage", classes="small")
            yield PushButton("− última", id="remove-stage", classes="small")
        with Horizontal(id="builder"):
            with Vertical(id="tree-side"):
                yield self._tree()
                with Horizontal(classes="toolbar"):
                    yield PushButton(
                        "Añadir", id="add", variant="success", classes="small"
                    )
                    yield PushButton("Sustituir", id="replace", classes="small")
                    yield PushButton("Borrar", id="remove", classes="small")
                    yield PushButton("↑", id="up", classes="small")
                    yield PushButton("↓", id="down", classes="small")
            yield NodeProperties(id="properties")
        with Collapsible(title="Simetrías (config3)", collapsed=False, id="symmetries"):
            yield SymmetryWrappers()
        with Collapsible(title=f"Opciones de {self.stage}", id="stage-options"):
            stage = experiment.evolution[self.stage]
            for key, help_text in STAGE_OPTIONS.items():
                yield FieldRow(
                    Entry(
                        stage,
                        key,
                        help=help_text,
                        is_optional=True,
                        topic=f"stage.{key}",
                    )
                )

    def on_mount(self):
        self.call_after_refresh(self._show_selected)

    async def recompose(self):
        await super().recompose()
        self._show_selected()

    def _module_names(self):
        return [
            (f"{name}  ({text})", name)
            for kind, text in KIND_NAMES.items()
            for name in self.catalog.names(kind)
        ]

    def _tree(self, selected=None):
        tree = TemplateTree("log ψ", id="template")
        tree.show_root = False
        tree.auto_expand = False  # a click only moves the cursor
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

    def _edit(self, change):
        """Apply change() -> path to select; a refused change is only reported."""
        try:
            selected = change()
        except arch.TemplateError as exc:
            self.app.notify(str(exc), severity="warning")
            return
        self._redraw(selected)

    def _choose(self, title, change):
        """Ask for a module in a list and apply change(name) -> path to select."""

        def chosen(name):
            if name is not None:
                self._edit(lambda: change(name))

        self.app.push_screen(ModuleScreen(title, self._module_names()), chosen)

    @on(Button.Pressed, "#add")
    def action_add_module(self):
        def change(name):
            target = self._selected
            is_leaf = target and arch.class_name(target[-1]) not in self.catalog.names(
                "flux"
            )
            if is_leaf:  # beside a simple module, not inside it
                target = target[:-1]
            if is_leaf and not target:
                raise arch.TemplateError("la raíz es un módulo simple: sustitúyela")
            arch.add_module(self.template, target, name, self.catalog)
            return target or (name,)

        self._choose("Añadir un módulo", change)

    @on(Button.Pressed, "#replace")
    def action_replace_module(self):
        if not self._selected:
            self.app.notify("elige en el árbol el módulo que cambias")
            return
        self._choose(
            f"Sustituir {self._selected[-1]}",
            lambda name: arch.replace_module(
                self.template, self._selected, name, self.catalog
            ),
        )

    @on(Button.Pressed, "#remove")
    def action_remove_module(self):
        if self._selected:
            self._edit(lambda: arch.remove_module(self.template, self._selected))

    @on(Button.Pressed, "#up")
    def action_module_up(self):
        self._move(-1)

    @on(Button.Pressed, "#down")
    def action_module_down(self):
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
        if event.value.strip():
            self._rename(event.value.strip())
        else:
            self.app.action_move_focus("right")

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
