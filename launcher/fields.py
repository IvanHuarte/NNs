"""Rows "label: control" that edit one entry of a configuration in place."""

import shlex
from dataclasses import dataclass, field

from textual import on
from textual.containers import Horizontal
from textual.message import Message
from textual.widgets import Input, Label, Select, Switch

from .navigation import Choice, TextBox, Toggle
from .values import ValueTextError, format_value, parse_value


@dataclass(frozen=True)
class Codec:
    """How a value is written in an input box."""

    to_text: object
    from_text: object


def _codes(text):
    codes = [code.strip() for code in text.split(",") if code.strip()]
    if not codes:
        raise ValueTextError("falta el código de los módulos (A: todos)")
    return codes


def _rates_text(rates):
    only_one = isinstance(rates, list) and len(rates) == 1
    return format_value(rates[0] if only_one else rates)


def _rates(text):
    rates = parse_value(text)
    return rates if isinstance(rates, list) else [rates]


def _arguments_text(arguments):
    return " ".join(shlex.quote(a) if set(a) & set(" \"'\\") else a for a in arguments)


def _arguments(text):
    try:
        return shlex.split(text)
    except ValueError as exc:
        raise ValueTextError(f"comillas sin cerrar: {text}") from exc


VALUE = Codec(format_value, parse_value)
TEXT = Codec(str, str.strip)
CODES = Codec(",".join, _codes)  # ["0", "01"] <-> 0,01
RATES = Codec(_rates_text, _rates)  # [0.01] <-> 0.01
ARGUMENTS = Codec(_arguments_text, _arguments)


@dataclass(frozen=True)
class Entry:
    """container[key], a dict entry or a list item, and how to edit it."""

    container: object
    key: object
    label: str = ""
    help: str = ""
    codec: Codec = VALUE
    choices: tuple = ()
    default: object = None
    is_bool: bool = False
    is_optional: bool = False  # an empty box removes the key: its default is used
    names: dict = field(default_factory=dict)  # choice -> text shown
    topic: str = ""  # its name in help.toml; the key if empty

    @property
    def is_set(self):
        return not isinstance(self.container, dict) or self.key in self.container

    @property
    def value(self):
        return self.container[self.key] if self.is_set else self.default


class FieldRow(Horizontal):
    """The control of an Entry: a switch, a list of choices or an input box."""

    class Changed(Message):
        def __init__(self, entry):
            super().__init__()
            self.entry = entry

    def __init__(self, entry):
        super().__init__(classes="field")
        self.entry = entry

    def compose(self):
        entry = self.entry
        yield Label(entry.label or str(entry.key), classes="field-label")
        if entry.is_bool or isinstance(entry.value, bool):
            yield Toggle(bool(entry.value))
        elif entry.choices:
            yield self._select()
        else:
            yield TextBox(self._text(), placeholder=self._placeholder(), compact=True)
        yield Label(entry.help, classes="field-help", markup=False)

    def _select(self):
        entry = self.entry
        choices = list(entry.choices)
        if entry.is_set and entry.value is not None and entry.value not in choices:
            choices.append(entry.value)  # written by hand: shown, the validator decides
        is_chosen = entry.is_set and entry.value is not None
        return Choice(
            [(entry.names.get(choice, str(choice)), choice) for choice in choices],
            value=entry.value if is_chosen else Select.NULL,
            allow_blank=entry.is_optional or not is_chosen,
            prompt=self._placeholder() or "elige",
            compact=True,
        )

    def _text(self):
        return self.entry.codec.to_text(self.entry.value) if self.entry.is_set else ""

    def _placeholder(self):
        entry = self.entry
        if entry.is_optional:
            return f"por defecto: {format_value(entry.default)}"
        return "" if entry.is_set else "obligatorio"

    @on(Switch.Changed)
    def _switched(self, event):
        event.stop()
        if event.value != bool(self.entry.value):
            self._store(event.value)

    @on(Select.Changed)
    def _selected(self, event):
        event.stop()
        if event.value is Select.NULL:
            self._clear()
        elif not self.entry.is_set or event.value != self.entry.value:
            self._store(event.value)

    @on(Input.Changed)
    def _typed(self, event):
        event.stop()
        self.remove_class("-invalid")
        self.tooltip = None
        if event.value == self._text():
            return
        if not event.value.strip() and self.entry.is_optional:
            self._clear()
            return
        try:
            value = self.entry.codec.from_text(event.value)
        except ValueTextError as exc:
            self.add_class("-invalid")
            self.tooltip = str(exc)
            return
        self._store(value)

    @on(Input.Submitted)
    def _entered(self, event):
        """Enter: go on to the next field, unless this one has to be corrected."""
        event.stop()
        if not self.has_class("-invalid"):
            self.app.action_move_focus("down")

    def _store(self, value):
        self.entry.container[self.entry.key] = value
        self.post_message(self.Changed(self.entry))

    def _clear(self):
        if self.entry.is_optional and self.entry.is_set:
            del self.entry.container[self.entry.key]
            self.post_message(self.Changed(self.entry))


def module_rows(name, container, fields):
    """Rows of the options of a module: those of its class and any other set."""
    known = {field["name"] for field in fields}
    for item in fields:
        yield FieldRow(
            Entry(
                container,
                item["name"],
                help=item["type"],
                choices=tuple(item["choices"] or ()),
                default=item["default"],
                is_bool=item["type"] == "bool",
                is_optional=not item["required"],
                topic=f"{name}.{item['name']}",
            )
        )
    for key, value in container.items():
        if key not in known and not isinstance(value, dict) and key != "on":
            yield FieldRow(Entry(container, key, help="opción no declarada"))


def dict_rows(container, topic, choices=None, prefix=""):
    """
    One row per value of a nested dict, labelled with its dotted path; topic is
    the name of the dict in help.toml.
    """
    for key, value in container.items():
        path = f"{prefix}{key}"
        if isinstance(value, dict) and value:
            yield from dict_rows(value, topic, choices, f"{path}.")
        else:
            options = tuple((choices or {}).get(path, ()))
            entry = Entry(
                container, key, label=path, choices=options, topic=f"{topic}.{path}"
            )
            row = FieldRow(entry)
            row.add_class("long-label")
            yield row


class NewOption(Horizontal):
    """A box that adds "name = value" to a dict: options not written so far."""

    class Added(Message):
        """The dict has a new option."""

    def __init__(self, container, known=""):
        super().__init__(classes="field long-label new-option")
        self._container, self._known = container, known

    def compose(self):
        yield Label("+ opción", classes="field-label")
        yield TextBox(placeholder="nombre = valor (Intro)", compact=True)
        yield Label(self._known, classes="field-help", markup=False)

    @on(Input.Submitted)
    def _submitted(self, event):
        event.stop()
        name, equals, text = event.value.partition("=")
        try:
            if not equals or not name.strip():
                raise ValueTextError("escribe nombre = valor")
            self._container[name.strip()] = parse_value(text)
        except ValueTextError as exc:
            self.app.notify(str(exc), severity="warning")
            return
        self.post_message(self.Added())
