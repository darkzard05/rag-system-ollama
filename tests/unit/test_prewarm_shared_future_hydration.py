"""A prewarm future shared by sessions or completed early must still hydrate.

The registry keys futures by ``docs_signature`` alone, so two sessions with the
same PDF share one extraction. The observable contract is that every session
waiting on that future ends up with ``pdf_annotations`` once extraction lands,
whether the future was still pending at adoption or finished before the final
message was persisted.
"""

from __future__ import annotations

import threading
import time
from typing import Any

from core.session import SessionManager
from ui.components import reference_plan as rp
from ui.components.streaming import _finalize_pdf_side_effects

_EXPECTED = [{"page": 1, "rects": [(1, 2, 3, 4)]}]


def _docs() -> list[dict[str, Any]]:
    return [
        {
            "page_content": "Shared document body with searchable text",
            "metadata": {
                "doc_id": "shared-doc",
                "page": 1,
                "source": "C:/docs/shared.pdf",
                "file_hash": "hash-shared",
            },
        }
    ]


def _cits() -> list[dict[str, Any]]:
    return [
        {
            "doc_id": "shared-doc",
            "page": 1,
            "section": "S",
            "text_span": "searchable text",
        }
    ]


def _setup(sid: str, msg_id: str, *, documents: list[Any] | None = None) -> None:
    SessionManager.reset_all_state(sid)
    SessionManager.set("pdf_file_path", "C:/docs/shared.pdf", sid)
    SessionManager.set("file_hash", "hash-shared", sid)
    SessionManager.set(
        "messages",
        [
            {
                "role": "assistant",
                "msg_type": "streaming",
                "msg_id": msg_id,
                "documents": _docs() if documents is None else documents,
                "citations": _cits(),
                "error": None,
            }
        ],
        sid,
    )


def _persist_documents(sid: str, msg_id: str) -> None:
    """Streaming placeholder를 확정된 documents로 교체한다 (주석은 유지)."""
    SessionManager.set(
        "messages",
        [
            {
                "role": "assistant",
                "msg_type": "general",
                "msg_id": msg_id,
                "documents": _docs(),
                "citations": _cits(),
                "error": None,
            }
        ],
        sid,
    )


def _clear_registry() -> None:
    with rp._registry_lock:
        rp._ACTIVE_PLANS.clear()
        rp._PREWARM_FUTURES.clear()
        rp._PREWARM_FILE_HASH.clear()
        rp._PREWARM_PLAN_HASH.clear()
        rp._PREWARM_CALLBACK_ATTACHED.clear()


def _wait_for(sid: str, timeout: float = 5.0) -> dict[str, Any] | None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        stored = SessionManager.get("pdf_annotations", None, sid)
        if stored and stored.get("annotations"):
            return stored
        time.sleep(0.01)
    return SessionManager.get("pdf_annotations", None, sid)


def test_second_session_reusing_a_pending_future_is_hydrated() -> None:
    sid_a, sid_b, msg = "shared-prewarm-a", "shared-prewarm-b", "m-shared"
    _setup(sid_a, msg)
    _setup(sid_b, msg)
    _clear_registry()
    gate = threading.Event()

    def slow(_docs_arg: Any) -> list[dict[str, Any]]:
        gate.wait(timeout=5)
        return list(_EXPECTED)

    try:
        assert (
            rp.note_stream_references(sid_a, msg, _docs(), _cits(), extractor=slow)
            is not None
        )
        rp.note_stream_references(sid_b, msg, _docs(), _cits(), extractor=slow)
        assert rp.adopt_prewarmed_annotations(sid_b, msg, _docs(), _cits()) is None

        gate.set()
        stored = _wait_for(sid_b)
        assert stored is not None, (
            "session B adopted the shared future but was never hydrated"
        )
        assert stored["annotations"] == _EXPECTED
    finally:
        gate.set()
        _clear_registry()
        SessionManager.reset_all_state(sid_a)
        SessionManager.reset_all_state(sid_b)


def test_future_completing_before_persistence_still_hydrates() -> None:
    sid, msg = "shared-prewarm-fast", "m-fast"
    _setup(sid, msg, documents=[])
    _clear_registry()

    try:
        plan = rp.note_stream_references(
            sid, msg, _docs(), _cits(), extractor=lambda _d: list(_EXPECTED)
        )
        assert plan is not None
        rp._PREWARM_FUTURES[plan.docs_signature].result(timeout=5)
        # Final persistence writes documents onto the same message and the
        # active plan is gone, so adoption misses.
        _persist_documents(sid, msg)
        rp.discard_reference_plan(sid, msg)
        _finalize_pdf_side_effects(sid, msg)

        stored = _wait_for(sid)
        assert stored is not None, (
            "future finished during streaming but no annotations were written"
        )
        assert stored["annotations"] == _EXPECTED
    finally:
        _clear_registry()
        SessionManager.reset_all_state(sid)
