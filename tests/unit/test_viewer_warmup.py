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
    # The fake __import__ below simulates a successful import, which in the
    # real world registers the component; mirror that in the registry
    # lookup. Tests for unregistered states override this per-test.
    monkeypatch.setattr(viewer, "_pdf_viewer_component_registered", lambda: True)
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
    answers = iter([False, True])  # pre-import: unregistered; post-import: healed
    monkeypatch.setattr(
        viewer, "_pdf_viewer_component_registered", lambda: next(answers)
    )
    poisoned = ModuleType("streamlit_pdf_viewer")
    # A completed ctx-less import: pdf_viewer is defined (only an in-flight
    # import lacks it, and those must never be evicted).
    poisoned.__dict__["pdf_viewer"] = object()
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


def test_warmup_heals_ctx_less_import_racing_the_cache_check(
    warmup_state, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A ctx-less import landing between the cache check and ``__import__``
    must not latch: the post-import registration check catches it and the
    retry evicts the poisoned entry."""
    # setitem (not delitem): the fake import below assigns into sys.modules
    # directly, and only a recorded setitem guarantees teardown removes it.
    monkeypatch.setitem(
        sys.modules, "streamlit_pdf_viewer", ModuleType("streamlit_pdf_viewer")
    )
    state = {"registered": False}
    attempts: list[str] = []

    def racy_import(name, *args, **kwargs):
        if name != "streamlit_pdf_viewer":
            return _REAL_IMPORT(name, *args, **kwargs)
        attempts.append(name)
        module = ModuleType(name)
        module.__dict__["pdf_viewer"] = object()  # completed import shape
        sys.modules[name] = module
        if len(attempts) > 1:
            state["registered"] = True
        return module

    monkeypatch.setattr("builtins.__import__", racy_import)
    monkeypatch.setattr(
        viewer, "_pdf_viewer_component_registered", lambda: state["registered"]
    )

    viewer._warm_pdf_viewer_component()

    assert attempts == ["streamlit_pdf_viewer", "streamlit_pdf_viewer"]
    assert state["registered"] is True
    assert viewer._PDF_VIEWER_WARMED is True


def test_warmup_rechecks_latched_flag_against_registry(
    warmup_state, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Latched flag, but the runtime registry is fresh/empty: heal, don't trust."""
    monkeypatch.setattr(viewer, "_PDF_VIEWER_WARMED", True)
    monkeypatch.delitem(sys.modules, "streamlit_pdf_viewer", raising=False)
    attempts: list[str] = []
    monkeypatch.setattr("builtins.__import__", _fake_import_factory(attempts, []))
    answers = iter([False, True])  # latched check: empty registry; post: healed
    monkeypatch.setattr(
        viewer, "_pdf_viewer_component_registered", lambda: next(answers)
    )

    viewer._warm_pdf_viewer_component()

    assert attempts == ["streamlit_pdf_viewer"]
    assert viewer._PDF_VIEWER_WARMED is True


def test_warmup_still_imports_when_registry_lookup_raises(
    warmup_state, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No Runtime yet: registry lookup raises — must fall through to import,
    not abort the warmup before the attempt (test-order regression)."""
    attempts: list[str] = []
    monkeypatch.setattr("builtins.__import__", _fake_import_factory(attempts, []))
    calls = {"n": 0}

    def flaky_registered() -> bool:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("Runtime hasn't been created!")
        return True

    monkeypatch.setattr(viewer, "_pdf_viewer_component_registered", flaky_registered)
    cached = ModuleType("streamlit_pdf_viewer")
    cached.__dict__["pdf_viewer"] = object()  # completed import shape
    monkeypatch.setitem(sys.modules, "streamlit_pdf_viewer", cached)

    viewer._warm_pdf_viewer_component()

    assert attempts == ["streamlit_pdf_viewer"]
    assert sys.modules.get("streamlit_pdf_viewer") is not cached
    assert viewer._PDF_VIEWER_WARMED is True


def test_warmup_does_not_latch_when_registration_never_happens(
    warmup_state, monkeypatch: pytest.MonkeyPatch
) -> None:
    attempts: list[str] = []
    monkeypatch.setattr("builtins.__import__", _fake_import_factory(attempts, []))
    monkeypatch.setattr(viewer, "_pdf_viewer_component_registered", lambda: False)
    monkeypatch.delitem(sys.modules, "streamlit_pdf_viewer", raising=False)

    viewer._warm_pdf_viewer_component()

    assert attempts == ["streamlit_pdf_viewer", "streamlit_pdf_viewer"]
    assert viewer._PDF_VIEWER_WARMED is False


def test_warmup_absorbs_ctx_lookup_failure(
    warmup_state, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Ctx lookup raising must not escape into render_pdf_area."""

    def exploding_ctx(suppress_warning=False):
        raise RuntimeError("ctx lookup exploded")

    monkeypatch.setattr(
        "streamlit.runtime.scriptrunner.get_script_run_ctx", exploding_ctx
    )
    attempts: list[str] = []
    monkeypatch.setattr("builtins.__import__", _fake_import_factory(attempts, []))

    with caplog.at_level(logging.WARNING, logger=viewer.logger.name):
        viewer._warm_pdf_viewer_component()  # must not raise
    assert "warmup skipped" in caplog.text
    assert attempts == []
    assert viewer._PDF_VIEWER_WARMED is False


def test_warmup_absorbs_ctx_import_failure(
    warmup_state, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Scriptrunner module without the ctx getter: warmup must not escape."""
    # A bare module in sys.modules makes ``from ... import get_script_run_ctx``
    # raise ImportError, which the warmup must absorb like any import failure.
    monkeypatch.setitem(
        sys.modules,
        "streamlit.runtime.scriptrunner",
        ModuleType("streamlit.runtime.scriptrunner"),
    )
    attempts: list[str] = []
    monkeypatch.setattr("builtins.__import__", _fake_import_factory(attempts, []))

    with caplog.at_level(logging.WARNING, logger=viewer.logger.name):
        viewer._warm_pdf_viewer_component()  # must not raise
    assert "warmup skipped" in caplog.text
    assert attempts == []
    assert viewer._PDF_VIEWER_WARMED is False


def test_warmup_does_not_evict_inflight_import(
    warmup_state, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A module another thread is still importing (no ``pdf_viewer`` yet)
    must never be evicted: deleting it breaks that import (KeyError) and
    executes the module twice. The import lock + post-check handle it."""
    inflight = ModuleType("streamlit_pdf_viewer")  # no pdf_viewer: still loading
    monkeypatch.setitem(sys.modules, "streamlit_pdf_viewer", inflight)
    attempts: list[str] = []
    monkeypatch.setattr("builtins.__import__", _fake_import_factory(attempts, []))
    # Fixture registry check returns True: by the time our __import__ unblocks,
    # the competitor's import has registered the component.

    viewer._warm_pdf_viewer_component()

    assert attempts == ["streamlit_pdf_viewer"]
    assert sys.modules.get("streamlit_pdf_viewer") is inflight
    assert viewer._PDF_VIEWER_WARMED is True


def test_render_accessor_heals_cached_unregistered_module(
    warmup_state, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The actual render accessor, not only the empty-state warm call, heals."""
    old_viewer = object()
    new_viewer = object()
    poisoned = ModuleType("streamlit_pdf_viewer")
    poisoned.__dict__["pdf_viewer"] = old_viewer
    poisoned_sub = ModuleType("streamlit_pdf_viewer.sub")
    monkeypatch.setitem(sys.modules, "streamlit_pdf_viewer", poisoned)
    monkeypatch.setitem(sys.modules, "streamlit_pdf_viewer.sub", poisoned_sub)

    healed = ModuleType("streamlit_pdf_viewer")
    healed.__dict__["pdf_viewer"] = new_viewer
    state = {"registered": False, "imported": False}
    attempts: list[str] = []

    def healing_import(name, *args, **kwargs):
        if name == "streamlit_pdf_viewer" and not state["imported"]:
            attempts.append(name)
            state["imported"] = True
            state["registered"] = True
            sys.modules[name] = healed
            return healed
        return _REAL_IMPORT(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", healing_import)
    monkeypatch.setattr(
        viewer, "_pdf_viewer_component_registered", lambda: state["registered"]
    )

    loaded = viewer._load_pdf_viewer_component()

    assert loaded is new_viewer
    assert attempts == ["streamlit_pdf_viewer"]
    assert sys.modules.get("streamlit_pdf_viewer") is healed
    assert sys.modules.get("streamlit_pdf_viewer.sub") is not poisoned_sub
    assert viewer._PDF_VIEWER_WARMED is True


def test_render_accessor_without_context_never_imports_or_returns(
    warmup_state, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No ScriptRunContext: fail before creating a poisoned cached module."""
    monkeypatch.setattr(
        "streamlit.runtime.scriptrunner.get_script_run_ctx",
        lambda suppress_warning=False: None,
    )
    monkeypatch.setattr(viewer, "_pdf_viewer_component_registered", lambda: False)
    monkeypatch.delitem(sys.modules, "streamlit_pdf_viewer", raising=False)
    attempts: list[str] = []
    monkeypatch.setattr("builtins.__import__", _fake_import_factory(attempts, []))

    with pytest.raises(viewer.PDFProcessingError, match="not registered"):
        viewer._load_pdf_viewer_component()

    assert attempts == []
    assert "streamlit_pdf_viewer" not in sys.modules
    assert viewer._PDF_VIEWER_WARMED is False


def test_render_accessor_never_returns_an_unregistered_component(
    warmup_state, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exhausted registration retries must not fall through to a render import."""
    monkeypatch.setattr(viewer, "_pdf_viewer_component_registered", lambda: False)
    monkeypatch.delitem(sys.modules, "streamlit_pdf_viewer", raising=False)
    attempts: list[str] = []

    def unregistered_import(name, *args, **kwargs):
        if name != "streamlit_pdf_viewer":
            return _REAL_IMPORT(name, *args, **kwargs)
        attempts.append(name)
        module = ModuleType(name)
        module.__dict__["pdf_viewer"] = object()
        sys.modules[name] = module
        return module

    monkeypatch.setattr("builtins.__import__", unregistered_import)

    with pytest.raises(viewer.PDFProcessingError, match="not registered"):
        viewer._load_pdf_viewer_component()

    # Exactly the warmup's two attempts; no third import in the render accessor.
    assert attempts == ["streamlit_pdf_viewer", "streamlit_pdf_viewer"]
    assert viewer._PDF_VIEWER_WARMED is False
