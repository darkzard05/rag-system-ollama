"""Adopted prewarm rects must keep the hash captured at submission time."""

from __future__ import annotations

from concurrent.futures import Future
from typing import Any

from core.session import SessionManager
from ui.components import reference_plan as rp
from ui.components import streaming as stream_mod
from ui.components.common import resolve_pdf_annotations

_SID = "prewarm-hash-stamp"
_MSG = "msg-hash-stamp"
_OLD = "hash-of-old-pdf"
_NEW = "hash-of-new-pdf"
_RECTS = [{"page": 1, "x": 1.0, "y": 2.0, "width": 3.0, "height": 4.0, "color": "red"}]


def test_adopted_annotations_are_not_stamped_with_the_current_hash() -> None:
    SessionManager.reset_all_state(_SID)
    SessionManager.set("pdf_file_path", "doc.pdf", _SID)
    SessionManager.set("file_hash", _OLD, _SID)
    docs: list[dict[str, Any]] = [
        {"page_content": "grounded body", "metadata": {"page": 1, "doc_id": "d1"}}
    ]
    SessionManager.add_message("user", "question", session_id=_SID, msg_id="u1")
    SessionManager.add_message(
        "assistant",
        "answer",
        session_id=_SID,
        msg_id=_MSG,
        documents=docs,
        citations=[{"doc_id": "d1", "page": 1}],
    )

    plan = rp._build_reference_plan(docs, [{"doc_id": "d1", "page": 1}], _MSG)
    future: Future[list[dict[str, Any]]] = Future()
    future.set_result(_RECTS)
    with rp._registry_lock:
        rp._ACTIVE_PLANS[(_SID, _MSG)] = plan
        rp._PREWARM_FUTURES[plan.docs_signature] = future
        rp._PREWARM_FILE_HASH[plan.docs_signature] = _OLD

    # A different PDF is uploaded while the answer is streaming.
    SessionManager.set("file_hash", _NEW, _SID)
    try:
        stream_mod._finalize_pdf_side_effects(_SID, _MSG)

        stored = SessionManager.get("pdf_annotations", None, _SID)
        assert stored is not None
        assert stored["file_hash"] == _OLD
        assert resolve_pdf_annotations(_SID, _NEW) == []
        assert resolve_pdf_annotations(_SID, _OLD) == _RECTS
    finally:
        with rp._registry_lock:
            rp._ACTIVE_PLANS.pop((_SID, _MSG), None)
            rp._PREWARM_FUTURES.pop(plan.docs_signature, None)
            rp._PREWARM_FILE_HASH.pop(plan.docs_signature, None)


def test_done_callback_without_captured_hash_never_stamps_current_hash() -> None:
    sid = "prewarm-hash-fallback"
    SessionManager.reset_all_state(sid)
    SessionManager.set("file_hash", _NEW, sid)

    callback = rp._make_prewarm_done_callback(sid, "sig-old-doc", None)
    future: Future[list[dict[str, Any]]] = Future()
    future.set_result([{"page": 4, "origin": "DOC-A"}])
    callback(future)

    assert resolve_pdf_annotations(sid, _NEW) == []
    stored = SessionManager.get("pdf_annotations", None, sid)
    assert not (isinstance(stored, dict) and stored.get("annotations")), (
        "uncaptured-hash annotations must not be stored under any hash"
    )
