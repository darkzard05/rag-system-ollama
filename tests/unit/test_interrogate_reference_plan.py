"""Regressions for verified prewarm/reference-plan weaknesses."""

from __future__ import annotations

from concurrent.futures import Future
from typing import Any

import pytest

from core.session import SessionManager
from ui.components import reference_plan as rp
from ui.components.reference_plan import _DOCS_SIG_CACHE, _docs_signature

_SID = "interrogate-ref-plan"


def _doc(doc_id: str, content: str) -> dict[str, Any]:
    return {
        "page_content": content,
        "metadata": {"doc_id": doc_id, "page": 1},
    }


def _clear() -> None:
    with rp._registry_lock:
        rp._ACTIVE_PLANS.clear()
        rp._PREWARM_FUTURES.clear()
        rp._PREWARM_FILE_HASH.clear()
        rp._PREWARM_CALLBACK_ATTACHED.clear()
    _DOCS_SIG_CACHE.clear()
    SessionManager.reset_all_state(_SID)


@pytest.fixture(autouse=True)
def _isolated() -> None:
    _clear()
    yield
    _clear()


def test_docs_signature_tracks_document_content() -> None:
    """A mutated document list must not inherit its previous signature."""
    docs = [_doc("a", "alpha chunk")]
    first = _docs_signature(docs)
    docs[0] = _doc("b", "beta chunk")
    assert _docs_signature(docs) != first


def test_stale_callback_does_not_overwrite_new_turn() -> None:
    """A discarded turn's future must never hydrate the current conversation."""
    old_docs = [_doc("old", "old chunk")]
    sig = _docs_signature(old_docs)
    SessionManager.set("pdf_file_path", "C:/docs/report.pdf", _SID)
    SessionManager.set("messages", [{"msg_id": "m1", "documents": old_docs}], _SID)
    future = Future[list[dict[str, Any]]]()
    rp._attach_prewarm_done_callback(future, _SID, "m1", sig, "hash-aaa")

    # The user starts a new chat and a new turn lands its own coordinates.
    SessionManager.reset_conversation(_SID)
    SessionManager.set(
        "messages",
        [{"msg_id": "m2", "documents": [_doc("new", "new chunk")]}],
        _SID,
    )
    SessionManager.set(
        "pdf_annotations",
        {"file_hash": "hash-aaa", "annotations": [{"origin": "TURN2"}]},
        _SID,
    )
    future.set_result([{"origin": "TURN1"}])

    stored = SessionManager.get("pdf_annotations", None, _SID)
    assert stored["annotations"][0].get("origin") != "TURN1"


def test_callback_accepts_legacy_list_payload() -> None:
    """A legacy list payload must be replaced, not crash the callback."""
    SessionManager.set("pdf_annotations", [{"page": 1, "rects": [(0, 0, 1, 1)]}], _SID)
    callback = rp._make_prewarm_done_callback(_SID, "sig", "hash-aaa")
    future = Future[list[dict[str, Any]]]()
    future.set_result([{"origin": "NEW_ANN"}])

    callback(future)

    stored = SessionManager.get("pdf_annotations", None, _SID)
    assert stored["annotations"][0]["origin"] == "NEW_ANN"
