"""Cross-session prewarm isolation regressions (Finding 7).

The prewarm registries are keyed by ``docs_signature`` only, and a document
without ``file_hash`` metadata falls back to its source path, so two sessions
with different PDFs can share a signature. Reuse and adoption must still be
scoped by the submitting session's file_hash: a session never receives
another session's future result or hash stamp, and the stored annotations
list must not be aliased across sessions.
"""

from __future__ import annotations

import time
from concurrent.futures import Future
from typing import Any

from langchain_core.documents import Document

from core.session import SessionManager
from ui.components import reference_plan as rp

_SID1 = "prewarm-xsession-sid1"
_SID2 = "prewarm-xsession-sid2"


def _clear_registries() -> None:
    with rp._registry_lock:
        rp._ACTIVE_PLANS.clear()
        rp._PREWARM_FUTURES.clear()
        rp._PREWARM_FILE_HASH.clear()
        rp._PREWARM_PLAN_HASH.clear()
        rp._PREWARM_CALLBACK_ATTACHED.clear()
        rp._PREWARM_TURN_HASH.clear()
    rp._DOCS_SIG_CACHE.clear()


def _shared_docs() -> list[Document]:
    return [
        Document(
            page_content="same content", metadata={"page": 1, "source": "shared.pdf"}
        )
    ]


def _setup_session(sid: str, file_hash: str) -> None:
    SessionManager.reset_all_state(sid)
    SessionManager.set("pdf_file_path", "shared.pdf", sid)
    SessionManager.set("file_hash", file_hash, sid)


def _wait_stored(sid: str, timeout: float = 5.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    stored: Any = None
    while time.monotonic() < deadline:
        stored = SessionManager.get("pdf_annotations", None, sid)
        if isinstance(stored, dict):
            return stored
        time.sleep(0.01)
    raise AssertionError(f"no pdf_annotations hydrated for {sid}: {stored!r}")


def _cleanup() -> None:
    _clear_registries()
    SessionManager.reset_all_state(_SID1)
    SessionManager.reset_all_state(_SID2)


def test_cross_session_hash_stamp_uses_each_sessions_own_hash() -> None:
    _clear_registries()
    _setup_session(_SID1, "hash-for-session-1")
    _setup_session(_SID2, "hash-for-session-2")
    calls: list[int] = []

    def extractor(_snapshot: list[Any]) -> list[dict[str, Any]]:
        calls.append(1)
        return []

    try:
        rp.note_stream_references(_SID1, "m1", _shared_docs(), [], extractor=extractor)
        rp.note_stream_references(_SID2, "m2", _shared_docs(), [], extractor=extractor)

        ann1 = _wait_stored(_SID1)
        ann2 = _wait_stored(_SID2)

        assert ann1["file_hash"] == "hash-for-session-1"
        assert ann2["file_hash"] == "hash-for-session-2"
        # Different file_hash identities must not share one extraction.
        assert len(calls) == 2
    finally:
        _cleanup()


def test_shared_annotations_list_is_not_aliased_across_sessions() -> None:
    _clear_registries()
    _setup_session(_SID1, "hash1")
    _setup_session(_SID2, "hash1")
    expected = [{"doc_id": "d", "page": 1, "annotations": []}]
    calls: list[int] = []

    def extractor(_snapshot: list[Any]) -> list[dict[str, Any]]:
        calls.append(1)
        return [{"doc_id": "d", "page": 1, "annotations": []}]

    try:
        rp.note_stream_references(_SID1, "m1", _shared_docs(), [], extractor=extractor)
        rp.note_stream_references(_SID2, "m2", _shared_docs(), [], extractor=extractor)

        ann1 = _wait_stored(_SID1)
        ann2 = _wait_stored(_SID2)
        assert ann1["annotations"] == expected
        assert ann2["annotations"] == expected
        # Same file_hash identity keeps the within-identity dedup.
        assert len(calls) == 1

        inner1 = ann1["annotations"]
        inner2 = ann2["annotations"]
        assert inner1 is not inner2
        inner1.append({"poison": True})

        stored2 = SessionManager.get("pdf_annotations", None, _SID2)
        assert stored2["annotations"] == expected
    finally:
        _cleanup()


def test_adopt_rejects_future_submitted_under_another_sessions_hash() -> None:
    _clear_registries()
    _setup_session(_SID1, "hash-a")
    _setup_session(_SID2, "hash-b")

    def extractor1(_snapshot: list[Any]) -> list[dict[str, Any]]:
        return [{"origin": "sid1"}]

    def extractor2(_snapshot: list[Any]) -> list[dict[str, Any]]:
        return [{"origin": "sid2"}]

    docs = _shared_docs()
    try:
        rp.note_stream_references(_SID1, "m1", docs, [], extractor=extractor1)
        plan2 = rp.note_stream_references(_SID2, "m2", docs, [], extractor=extractor2)
        assert plan2 is not None
        with rp._registry_lock:
            future2 = rp._PREWARM_FUTURES[plan2.docs_signature]
        assert future2.result(timeout=5) == [{"origin": "sid2"}]

        # The registry now points at sid2's future; sid1 must not adopt it.
        assert rp.adopt_prewarmed_annotations(_SID1, "m1", docs, []) is None
        assert rp.adopt_prewarmed_annotations(_SID2, "m2", docs, []) == [
            {"origin": "sid2"}
        ]

        stored1 = _wait_stored(_SID1)
        assert stored1["file_hash"] == "hash-a"
        assert stored1["annotations"] == [{"origin": "sid1"}]
    finally:
        _cleanup()


def test_adopt_returns_a_copy_detached_from_the_future_result() -> None:
    _clear_registries()
    sid, msg = "prewarm-xsession-adopt-copy", "m-copy"
    SessionManager.reset_all_state(sid)
    docs: list[Any] = [{"page_content": "hello world", "metadata": {"page": 1}}]
    plan = rp._build_reference_plan(docs, [], msg)
    rects = [{"page": 1, "x": 3.0, "y": 4.0}]
    future: Future[list[dict[str, Any]]] = Future()
    future.set_result(list(rects))
    with rp._registry_lock:
        rp._ACTIVE_PLANS[(sid, msg)] = plan
        rp._PREWARM_FUTURES[plan.docs_signature] = future
    try:
        adopted = rp.adopt_prewarmed_annotations(sid, msg, docs, [])
        assert adopted == rects
        assert adopted is not None
        adopted.append({"poison": True})
        assert future.result(timeout=0) == rects
    finally:
        _clear_registries()
        SessionManager.reset_all_state(sid)
