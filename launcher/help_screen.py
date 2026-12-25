"""The box that explains things: on a double click, or with F4 for the focus."""

from rich.text import Text
from textual import events, on
from textual.binding import Binding
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, Label, Select, Static

from .help import explain
from .navigation import DOUBLE_CLICK_S, PushButton, TextScroll

SECTIONS = (("Qué es", "what"), ("Para qué", "why"), ("Ejemplo", "example"))


def explanation_text(explanation):
    text = Text()
    for heading, name in SECTIONS:
        if getattr(explanation, name):
            text.append(f"{heading}\n", style="bold")
            text.append(f"{getattr(explanation, name)}\n\n")
    text.append("\n".join(explanation.facts), style="dim")
    text.rstrip()
    return text


class HelpScreen(ModalScreen):
    AUTO_FOCUS = "#close"
    BINDINGS = [
        Binding("escape,f4", "dismiss(None)", "Cerrar"),
        Binding("up", "scroll('up')", show=False),
        Binding("down", "scroll('down')", show=False),
    ]

    def __init__(self, explanation):
        super().__init__()
        self.explanation = explanation

    def compose(self):
        with Vertical(classes="dialog help"):
            yield Label(self.explanation.title, classes="section", markup=False)
            with TextScroll():
                yield Static(explanation_text(self.explanation))
            yield PushButton("Cerrar", id="close")

    def action_scroll(self, direction):
        getattr(self.query_one(TextScroll), f"scroll_{direction}")()

    @on(Button.Pressed)
    def _close(self):
        self.dismiss(None)


class ExplainOnDoubleClick:
    """
    Mixin of the App. Clicks are counted here, before any widget sees them:
    many widgets keep their clicks for themselves.
    """

    CLICK_CHAIN_TIME_THRESHOLD = DOUBLE_CLICK_S
    _pressed_at = None
    _first_click = None  # (offset, time, explanation)

    async def on_event(self, event):
        is_new = isinstance(event, events.MouseEvent) and not event.is_forwarded
        if is_new and isinstance(event, events.MouseDown):
            self._pressed_at = event.screen_offset if event.button == 1 else None
        is_click = (
            is_new
            and isinstance(event, events.MouseUp)
            and event.screen_offset == self._pressed_at
        )
        # What is under the mouse now: the click itself may change it
        explanation = self._explanation_at(*event.screen_offset) if is_click else None
        await super().on_event(event)
        if is_click:
            self._count_click(event, explanation)

    def _explanation_at(self, x, y):
        if isinstance(self.screen, HelpScreen):
            return None
        widget, _ = self.screen.get_widget_at(x, y)
        return explain(widget, self.screen.get_style_at(x, y).meta.get("line"))

    def _count_click(self, event, explanation):
        first, self._first_click = self._first_click, None
        if first is not None:
            offset, time, explained = first
            if offset == event.screen_offset and event.time - time <= DOUBLE_CLICK_S:
                self._show(explained)
                return
        self._first_click = (event.screen_offset, event.time, explanation)

    def action_explain(self):
        """Explain what has the focus."""
        if self.focused is not None:
            self._show(explain(self.focused))

    def _show(self, explanation):
        if explanation is None:
            return
        screen = self.screen

        def closed(_):
            screen.clear_selection()  # a double click also selects the text

        for choice in screen.query(Select):
            choice.expanded = False
        self.push_screen(HelpScreen(explanation), closed)
