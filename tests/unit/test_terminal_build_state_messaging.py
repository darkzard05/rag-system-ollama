"""Terminal build states never render in-flight/waiting wording.

Two instances of the same class shipped on 2026-12-19 and neither had a
committed test (both were verified only with a manual interrogate probe):

- ``4f67011``: the panel's terminal CANCELLED label reused the in-flight
  ``build_cancelled`` caption ("Cancelling analysis...") by stripping the
  ellipsis, so a finished cancel still read as ongoing. Fixed with the
  terminal-only ``build_cancelled_status`` key.
- ``aa14146``: ``_resolve_chat_input_state`` mapped terminal ERROR/CANCELLED
  to ``chat_placeholder_not_ready`` ("...please wait a moment") while the
  panel already showed a terminal error with a Retry CTA. Fixed with the
  terminal-only ``chat_placeholder_build_failed`` key and a branch placed
  before the not-ready fallback.

This file pins both surfaces: terminal phases must resolve to terminal-only
wording, and the wait-inducing fallbacks must not answer a terminal build
state. A reordered branch or a reused in-flight key fails here.
"""

from __future__ import annotations

import pytest

from core.build_state import BuildPhase, cancel_build, fail_build, initial_build_state
from core.session import SessionManager
from ui.components.chat import _resolve_chat_input_state
from ui.components.doc_analysis.viewmodel import to_viewmodel
from ui.strings import set_lang, t


def test_cancelled_viewmodel_label_is_terminal_not_in_flight() -> None:
    """The terminal CANCELLED panel label must not be the in-flight caption."""
    set_lang("en")
    build = initial_build_state("document.pdf", "hash_123")
    cancel_build(build)

    vm = to_viewmodel(build)
    assert vm is not None
    assert vm.status_state == "error"
    assert "retry" in vm.actions
    assert t("build_cancelled_status") in vm.label
    # The in-flight caption ("Cancelling analysis...") must not leak into the
    # terminal label, in its raw or ellipsis-stripped form.
    in_flight = t("build_cancelled")
    assert in_flight not in vm.label
    assert in_flight.replace("...", "").strip() not in vm.label


def test_error_viewmodel_uses_terminal_error_label() -> None:
    """The terminal ERROR panel label is the error label, not a progress one."""
    set_lang("en")
    build = initial_build_state("document.pdf", "hash_123")
    fail_build(build, "boom")

    vm = to_viewmodel(build)
    assert vm is not None
    assert vm.status_state == "error"
    assert "retry" in vm.actions
    assert t("build_phase_error") in vm.label
    assert vm.show_error is True


@pytest.mark.parametrize("phase", [BuildPhase.ERROR, BuildPhase.CANCELLED])
def test_terminal_build_state_placeholder_is_not_waiting(phase: BuildPhase) -> None:
    """A terminal build state must not fall through to the wait-inducing placeholder."""
    sid = f"terminal-placeholder-{phase.name.lower()}"
    SessionManager.reset_all_state(sid)
    build = SessionManager.init_build_state("doc.pdf", "hash1", session_id=sid)
    SessionManager.set("last_uploaded_file_name", "doc.pdf", sid)
    if phase is BuildPhase.ERROR:
        fail_build(build, "boom")
    else:
        cancel_build(build)
    SessionManager.finalize_build_state(build, session_id=sid)

    set_lang("ko")
    try:
        placeholder, disabled = _resolve_chat_input_state(sid)
        expected = t("chat_placeholder_build_failed")
        waiting = t("chat_placeholder_not_ready")
    finally:
        set_lang("en")

    assert placeholder == expected
    assert placeholder != waiting
    assert disabled is True
    SessionManager.reset_all_state(sid)
