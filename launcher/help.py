"""What each thing of the launcher is, from help.toml."""

import tomllib
from dataclasses import dataclass
from pathlib import Path

from textual.widgets import Button, Label, Tab, Tree
from textual.widgets._select import SelectOverlay

from .architecture import class_name
from .fields import FieldRow
from .values import format_value

TEXTS = tomllib.loads(Path(__file__).with_name("help.toml").read_text("utf-8"))
NOT_WRITTEN = ("Todavía sin explicación: se escribe en launcher/help.toml.", "", "")
STAGE_REFERENCE = (
    "Reutiliza la red de otra etapa.",
    "No repetir la plantilla: las simetrías se vuelven a añadir encima.",
    "stage0",
)


@dataclass(frozen=True)
class Explanation:
    title: str
    what: str
    why: str = ""
    example: str = ""
    facts: tuple = ()  # lines about the control itself: value, default, choices


def find_option(topic):
    """The text of "CvT3.kernel", or else of "kernel"; None if there is none."""
    parts = topic.split(".")
    for start in range(len(parts)):
        text = TEXTS["options"].get(".".join(parts[start:]))
        if text:
            return text
    return TEXTS["modules"].get(topic)


def explain_module(name):
    if name.startswith("stage"):
        return Explanation(name, *STAGE_REFERENCE)
    return Explanation(name, *TEXTS["modules"].get(class_name(name), NOT_WRITTEN))


def explain_entry(entry):
    facts = []
    if entry.is_set:
        facts.append(f"Valor ahora: {format_value(entry.value)}")
    if entry.is_optional:
        facts.append(f"Por defecto: {format_value(entry.default)}")
    if entry.choices:
        shown = [str(entry.names.get(c, c)) for c in entry.choices if c != ""]
        facts.append(f"Opciones: {', '.join(shown)}")
    text = find_option(entry.topic or str(entry.key)) or NOT_WRITTEN
    return Explanation(entry.label or str(entry.key), *text, tuple(facts))


def explain(widget, line=None):
    """
    The explanation of a widget: its own or, going up, that of the first
    container that has one. line: the line of a tree under the mouse.
    """
    if isinstance(widget, SelectOverlay):
        widget = widget.parent
    for candidate in widget.ancestors_with_self:
        if isinstance(candidate, FieldRow):
            return explain_entry(candidate.entry)
        if isinstance(candidate, Tree) and candidate.id == "template":
            node = candidate.cursor_node
            if line is not None:
                node = candidate.get_node_at_line(line)
            if node is not None and node.data:
                return explain_module(node.data[-1])
        for name in _names(candidate):
            if name.startswith("callback-"):
                name = name.removeprefix("callback-")
                return Explanation(name, *find_option(f"callback.{name}"))
            if name in TEXTS["places"]:
                title = TEXTS["titles"].get(name) or _own_text(widget) or name
                return Explanation(title, *TEXTS["places"][name])
    return None


def _names(widget):
    """Names under which a widget can be in [places], the most precise first."""
    if widget.id:
        yield widget.id.removeprefix("--content-tab-")
    yield from sorted(widget.classes, key=len, reverse=True)
    yield _own_text(widget)
    yield from (cls.__name__ for cls in type(widget).__mro__)


def _own_text(widget):
    if isinstance(widget, Button | Tab):
        return str(widget.label)
    return str(widget.content) if isinstance(widget, Label) else ""
