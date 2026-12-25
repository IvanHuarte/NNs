"""
Moving through the launcher with the keyboard alone.

The windows are levels: window bar > tab bar > fields > options of a module or
an open list. Enter goes one level down, Escape one up, and the arrows move
inside a level. The arrows follow the layout: up and down between the children
of vertical containers, left and right between those of horizontal ones. The
mouse needs nothing from here.
"""

from textual.binding import Binding
from textual.containers import VerticalScroll
from textual.widgets import (
    Button,
    ContentSwitcher,
    Input,
    RichLog,
    Select,
    Switch,
    TabbedContent,
    TabPane,
    Tabs,
)
from textual.widgets._select import SelectOverlay

ARROWS = [
    Binding(key, f"app.move_focus('{key}')", show=False)
    for key in ("up", "down", "left", "right")
]
LEVEL_KEYS = [
    Binding("enter", "enter_level", "Entrar"),
    Binding("escape", "leave_level", "Volver"),
    *ARROWS,
]
DIALOG_KEYS = [*ARROWS, Binding("f4", "app.explain", "¿Qué es?")]
FORWARD = ("down", "right")
DOUBLE_CLICK_S = 0.3  # longest time between the two clicks


class Navigation:
    """Mixin of the App: the actions of LEVEL_KEYS (Textual reads no BINDINGS here)."""

    def action_move_focus(self, direction):
        focused = self.focused
        if isinstance(focused, SelectOverlay):  # an open list has its own keys
            return
        if focused is None or (isinstance(focused, Tabs) and direction == "down"):
            self.action_enter_level()
        elif isinstance(focused, Tabs):
            self.action_leave_level()
        elif (target := neighbour(focused, direction)) is not None:
            target.focus()
        elif direction == "up":
            self.action_leave_level()

    def action_enter_level(self):
        """From a bar of tabs to the first control of the active one."""
        focused = self.focused
        if focused is None:
            focus_bar(self.query(TabbedContent).first())
        elif isinstance(focused, Tabs):
            tabbed = next(w for w in focused.ancestors if isinstance(w, TabbedContent))
            enter(tabbed.active_pane)

    def action_leave_level(self):
        """To what opened this level: a widget named in PARENT, or its tab."""
        focused = self.focused
        if focused is None:
            focus_bar(self.query(TabbedContent).first())
            return
        for widget in focused.ancestors:
            parent = getattr(widget, "PARENT", None)
            if parent:
                self.screen.query_one(parent).focus()
                return
            if isinstance(widget, TabPane):
                focus_bar(
                    next(w for w in widget.ancestors if isinstance(w, TabbedContent))
                )
                return


def focus_bar(tabbed):
    tabbed.query(Tabs).first().focus()


def enter(widget):
    """Focus the first control shown inside widget, if there is any."""
    for control in _controls(widget):
        control.focus()
        return


def _controls(widget):
    """What can take the focus in widget, itself included, in reading order."""
    return [w for w in widget.screen.focus_chain if widget in w.ancestors_with_self]


def _axis(widget):
    return "horizontal" if widget.layout.name == "horizontal" else "vertical"


def neighbour(focused, direction):
    """The next control in a direction inside its tab or dialog; None at the edge."""
    axis = "vertical" if direction in ("up", "down") else "horizontal"
    child = focused
    for parent in focused.ancestors:
        if _axis(parent) == axis and not isinstance(parent, ContentSwitcher):
            siblings = list(parent.children)
            index = siblings.index(child)
            after, before = siblings[index + 1 :], siblings[:index][::-1]
            for sibling in after if direction in FORWARD else before:
                if _controls(sibling):
                    return _descend(sibling, axis, direction, focused.region.x)
        if isinstance(parent, TabPane) or parent is focused.screen:
            return None
        child = parent
    return None


def _descend(widget, axis, direction, column):
    """The control of widget met first when it is entered moving in a direction."""
    while not widget.can_focus:
        children = [child for child in widget.children if _controls(child)]
        if _axis(widget) != axis:
            # Across a row: stay in the column. Beside a column: start at its top
            is_row = _axis(widget) == "horizontal"
            widget = (
                min(children, key=lambda child: _distance(child, column))
                if is_row
                else children[0]
            )
        else:
            widget = children[0 if direction in FORWARD else -1]
    return widget


def _distance(widget, column):
    region = widget.region
    return max(region.x - column, column - region.right + 1, 0)


# ------------------------------------------------------------------ controls


class Form(VerticalScroll, can_focus=False, inherit_bindings=False):
    """
    A column of controls. The arrows move between them instead of scrolling, and
    the focus stays on the same control when the column is composed again.
    """

    BINDINGS = [
        Binding("pageup", "page_up", show=False),
        Binding("pagedown", "page_down", show=False),
    ]

    async def recompose(self):
        await recompose_in_place(self, super().recompose)


async def recompose_in_place(widget, recompose):
    """Await recompose() and give the focus back to the control that had it."""
    before = _controls(widget) if widget.is_attached else []
    focused = widget.screen.focused if before else None
    if isinstance(focused, SelectOverlay):
        focused = focused.parent
    if focused not in before:
        await recompose()
        return
    index, signature = before.index(focused), _signature(focused)
    await recompose()
    after = _controls(widget)
    same = [i for i, w in enumerate(after) if _signature(w) == signature]
    if same:
        after[min(same, key=lambda i: abs(i - index))].focus()
    elif after:
        after[min(index, len(after) - 1)].focus()


def _signature(control):
    """What tells a control from its neighbours before and after a recompose."""
    entry = getattr(control.parent, "entry", None)
    return (
        type(control),
        control.id,
        frozenset(c for c in control.classes if not c.startswith("-")),  # no states
        (entry.label, entry.key) if entry else None,
    )


class PatientClick:
    """
    Mixin of a control whose click waits for a possible second one: a double
    click explains the control (help_screen.py) and must not use it.
    """

    _waiting = None

    def _on_click(self, event):
        event.stop()
        event.prevent_default()
        if self._waiting is not None:
            self._waiting.stop()
            self._waiting = None
        if event.chain == 1:
            self._waiting = self.set_timer(DOUBLE_CLICK_S, self.use)


class PushButton(PatientClick, Button):
    def use(self):
        self.press()


class Toggle(PatientClick, Switch):
    def use(self):
        self.toggle()


class TextBox(Input):
    """An input box; the arrows leave it at the ends of the text."""

    def action_cursor_left(self, select=False):
        if not select and self.selection.is_empty and self.cursor_position == 0:
            self.app.action_move_focus("left")
        else:
            super().action_cursor_left(select)

    def action_cursor_right(self, select=False):
        if not select and self.cursor_at_end:
            self.app.action_move_focus("right")
        else:
            super().action_cursor_right(select)


class Choice(Select, inherit_bindings=False):
    """A list of choices opened with Enter; the arrows go to other controls."""

    BINDINGS = [Binding("enter,space", "show_overlay", "Abrir lista", show=False)]


class EdgeTree:
    """Mixin of a Tree; the arrows leave it at its first and last lines."""

    def action_cursor_up(self):
        line = self.cursor_line
        super().action_cursor_up()
        if self.cursor_line == line or line == -1:
            self.app.action_move_focus("up")

    def action_cursor_down(self):
        line = self.cursor_line
        super().action_cursor_down()
        if self.cursor_line == line:
            self.app.action_move_focus("down")


EDGE_SCROLL_KEYS = [
    Binding("up", "up_or_leave", show=False),
    Binding("down", "down_or_leave", show=False),
    Binding("left", "app.move_focus('left')", show=False),
    Binding("right", "app.move_focus('right')", show=False),
]


class EdgeScroll:
    """Mixin of a scrolled text; with EDGE_SCROLL_KEYS the arrows leave its ends."""

    def action_up_or_leave(self):
        if self.scroll_offset.y <= 0:
            self.app.action_move_focus("up")
        else:
            self.scroll_up()

    def action_down_or_leave(self):
        if self.scroll_offset.y >= self.max_scroll_y:
            self.app.action_move_focus("down")
        else:
            self.scroll_down()


class TextScroll(EdgeScroll, VerticalScroll):
    BINDINGS = EDGE_SCROLL_KEYS


class LogView(EdgeScroll, RichLog):
    BINDINGS = EDGE_SCROLL_KEYS
