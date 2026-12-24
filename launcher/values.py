"""Configuration values as the text of an input box, and back."""

import json


class ValueTextError(ValueError):
    """The text is not a value a configuration can hold."""


WORDS = {"none": None, "null": None, "true": True, "false": False}
JSON_STARTS = ("[", "{", '"')


def parse_value(text):
    """
    The value written in text: JSON, or a bare string (exp(0.007,0.0005), sgd).
    None/True/False are accepted in any case. Text that starts like a list, a
    dict or a quoted string must be valid JSON.
    """
    text = text.strip()
    if text.lower() in WORDS:
        return WORDS[text.lower()]
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        if not text or text.startswith(JSON_STARTS):
            raise ValueTextError(f"{text!r} no es JSON válido: {exc.msg}") from exc
        return text


def format_value(value):
    """Text that parse_value turns back into value."""
    if isinstance(value, str):
        try:
            if parse_value(value) == value:
                return value
        except ValueTextError:
            pass
        return json.dumps(value, ensure_ascii=False)
    return json.dumps(value, ensure_ascii=False)
