"""select_matplotlib_backend: QtAgg on a local display, Agg otherwise or as fallback."""

import matplotlib
import pytest

from Hydra.callback.plot_backend import select_matplotlib_backend


@pytest.fixture
def requested(monkeypatch):
    """Record the backends requested; QtAgg raises as on a headless machine."""
    calls = []

    def fake_use(name):
        calls.append(name)
        if name == "QtAgg":
            raise ImportError("Cannot load backend 'QtAgg' ... 'headless'")

    monkeypatch.setattr(matplotlib, "use", fake_use)
    return calls


def test_unreachable_display_falls_back_to_agg(monkeypatch, requested):
    monkeypatch.setenv("DISPLAY", ":0")
    assert select_matplotlib_backend() == "Agg"
    assert requested == ["QtAgg", "Agg"]


def test_ssh_forwarded_display_uses_agg(monkeypatch, requested):
    monkeypatch.setenv("DISPLAY", "localhost:10.0")
    assert select_matplotlib_backend() == "Agg"
    assert requested == ["Agg"]


def test_no_display_uses_agg(monkeypatch, requested):
    monkeypatch.delenv("DISPLAY", raising=False)
    assert select_matplotlib_backend() == "Agg"
    assert requested == ["Agg"]


def test_local_display_with_qt_uses_qtagg(monkeypatch):
    calls = []
    monkeypatch.setattr(matplotlib, "use", calls.append)
    monkeypatch.setenv("DISPLAY", ":0")
    assert select_matplotlib_backend() == "QtAgg"
    assert calls == ["QtAgg"]
