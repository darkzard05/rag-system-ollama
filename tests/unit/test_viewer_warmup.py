"""``_warm_pdf_viewer_component`` failure handling regressions.

The warmup is best-effort: a failed import must neither escape into
``render_pdf_area`` (which would show a misleading PDF error on the
empty-state first frame) nor latch ``_PDF_VIEWER_WARMED`` permanently
(which would silently lose the warmup after one transient failure).
"""

import builtins
import logging
import sys
from pathlib import Path
from types import ModuleType

import pytest

sys.path.append(str(Path(__file__).parent.parent.parent / "src"))

from ui.components import viewer

_REAL_IMPORT = builtins.__import__


def _fake_import_factory(attempts: list[str], failures: list[BaseException]):
    """Import stand-in: ``streamlit_pdf_viewer`` fails per ``failures`` queue."""

    def fake_import(name, *args, **kwargs):
        if name != "streamlit_pdf_viewer":
            return _REAL_IMPORT(name, *args, **kwargs)
        attempts.append(name)
        if failures:
            raise failures.pop(0)
        return ModuleType(name)

    return fake_import


@pytest.fixture
def warmup_state(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(viewer, "_PDF_VIEWER_WARMED", False)
    # Tests run bare (no ScriptRunContext); pretend a script thread exists
    # so the import path is exercised. The ctx-absent case overrides this.
    monkeypatch.setattr(
        "streamlit.runtime.scriptrunner.get_script_run_ctx",
        lambda suppress_warning=False: object(),
    )
    return viewer


def test_warmup_retries_after_transient_import_error(
    warmup_state, monkeypatch: pytest.MonkeyPatch
) -> None:
    attempts: list[str] = []
    monkeypatch.setattr(
        "builtins.__import__",
        _fake_import_factory(attempts, [ImportError("transient")]),
    )

    viewer._warm_pdf_viewer_component()
    assert viewer._PDF_VIEWER_WARMED is False

    viewer._warm_pdf_viewer_component()
    assert attempts == ["streamlit_pdf_viewer", "streamlit_pdf_viewer"]
    assert viewer._PDF_VIEWER_WARMED is True


def test_warmup_absorbs_non_import_error_and_retries(
    warmup_state, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    attempts: list[str] = []
    monkeypatch.setattr(
        "builtins.__import__",
        _fake_import_factory(attempts, [RuntimeError("declare_component exploded")]),
    )

    with caplog.at_level(logging.WARNING, logger=viewer.logger.name):
        viewer._warm_pdf_viewer_component()  # must not raise
    assert "warmup skipped" in caplog.text
    assert viewer._PDF_VIEWER_WARMED is False

    viewer._warm_pdf_viewer_component()
    assert attempts == ["streamlit_pdf_viewer", "streamlit_pdf_viewer"]
    assert viewer._PDF_VIEWER_WARMED is True


def test_warmup_noops_without_script_run_ctx(
    warmup_state, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No ScriptRunContext: import must not run (registration would be lost)."""
    attempts: list[str] = []
    monkeypatch.setattr("builtins.__import__", _fake_import_factory(attempts, []))
    monkeypatch.setattr(
        "streamlit.runtime.scriptrunner.get_script_run_ctx",
        lambda suppress_warning=False: None,
    )

    viewer._warm_pdf_viewer_component()
    assert attempts == []
    assert viewer._PDF_VIEWER_WARMED is False

    # Once a script context exists the same call warms and latches.
    monkeypatch.setattr(
        "streamlit.runtime.scriptrunner.get_script_run_ctx",
        lambda suppress_warning=False: object(),
    )
    viewer._warm_pdf_viewer_component()
    assert attempts == ["streamlit_pdf_viewer"]
    assert viewer._PDF_VIEWER_WARMED is True


def test_warmup_reimports_cached_unregistered_module(
    warmup_state, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ctx-less cached import: warmup must evict it so registration re-runs."""
    attempts: list[str] = []
    monkeypatch.setattr("builtins.__import__", _fake_import_factory(attempts, []))
    monkeypatch.setattr(viewer, "_pdf_viewer_component_registered", lambda: False)
    poisoned = ModuleType("streamlit_pdf_viewer")
    poisoned_sub = ModuleType("streamlit_pdf_viewer.sub")
    monkeypatch.setitem(sys.modules, "streamlit_pdf_viewer", poisoned)
    monkeypatch.setitem(sys.modules, "streamlit_pdf_viewer.sub", poisoned_sub)

    viewer._warm_pdf_viewer_component()

    assert attempts == ["streamlit_pdf_viewer"]
    assert sys.modules.get("streamlit_pdf_viewer") is not poisoned
    assert sys.modules.get("streamlit_pdf_viewer.sub") is not poisoned_sub
    assert viewer._PDF_VIEWER_WARMED is True


def test_warmup_keeps_registered_cached_module(
    warmup_state, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Already-registered cached import: warmup must not evict/re-register."""
    attempts: list[str] = []
    monkeypatch.setattr("builtins.__import__", _fake_import_factory(attempts, []))
    monkeypatch.setattr(viewer, "_pdf_viewer_component_registered", lambda: True)
    cached = ModuleType("streamlit_pdf_viewer")
    monkeypatch.setitem(sys.modules, "streamlit_pdf_viewer", cached)

    viewer._warm_pdf_viewer_component()

    assert sys.modules.get("streamlit_pdf_viewer") is cached
    assert viewer._PDF_VIEWER_WARMED is True


def test_warmup_latches_only_after_success(
    warmup_state, monkeypatch: pytest.MonkeyPatch
) -> None:
    attempts: list[str] = []
    monkeypatch.setattr("builtins.__import__", _fake_import_factory(attempts, []))

    viewer._warm_pdf_viewer_component()
    viewer._warm_pdf_viewer_component()

    assert attempts == ["streamlit_pdf_viewer"]
    assert viewer._PDF_VIEWER_WARMED is True
