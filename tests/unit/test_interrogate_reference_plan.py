"""Regressions for verified prewarm/reference-plan weaknesses."""

from __future__ import annotations

import threading
import time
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
        rp._PREWARM_PLAN_HASH.clear()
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
    rp._attach_prewarm_done_callback(future, _SID, "m1", sig, "plan-aaa", "hash-aaa")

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


def test_new_turn_on_a_shared_future_hydrates_its_own_annotations() -> None:
    """A discarded turn must not block the next turn on the same documents."""
    docs = [_doc("a", "alpha chunk")]
    cits = [{"doc_id": "a", "text_span": "alpha"}]
    sig = _docs_signature(docs)
    expected = [{"page": 1, "x": 1.0, "y": 1.0, "width": 2.0, "height": 2.0}]
    gate = threading.Event()

    def slow(_snapshot: list[Any]) -> list[dict[str, Any]]:
        gate.wait(timeout=5)
        return list(expected)

    SessionManager.set("pdf_file_path", "C:/docs/report.pdf", _SID)
    SessionManager.set("file_hash", "hash-shared", _SID)
    SessionManager.set("messages", [{"msg_id": "m1", "documents": docs}], _SID)
    rp.note_stream_references(_SID, "m1", docs, cits, extractor=slow)
    future = rp._PREWARM_FUTURES[sig]

    SessionManager.reset_conversation(_SID)
    SessionManager.set("messages", [{"msg_id": "m2", "documents": docs}], _SID)
    rp.note_stream_references(_SID, "m2", docs, cits, extractor=slow)
    assert rp.adopt_prewarmed_annotations(_SID, "m2", docs, cits) is None

    gate.set()
    future.result(timeout=5)
    deadline = time.monotonic() + 5.0
    stored = SessionManager.get("pdf_annotations", None, _SID)
    while time.monotonic() < deadline and not (
        isinstance(stored, dict) and stored.get("annotations")
    ):
        time.sleep(0.01)
        stored = SessionManager.get("pdf_annotations", None, _SID)
    assert isinstance(stored, dict)
    assert stored["annotations"] == expected


def test_stale_future_does_not_hydrate_an_emptied_timeline() -> None:
    """New Chat clears the timeline, which is not pre-persistence streaming."""
    docs = [_doc("old", "old chunk")]
    sig = _docs_signature(docs)
    gate = threading.Event()

    def slow(_snapshot: list[Any]) -> list[dict[str, Any]]:
        gate.wait(timeout=5)
        return [{"origin": "TURN1"}]

    SessionManager.set("pdf_file_path", "C:/docs/report.pdf", _SID)
    SessionManager.set("file_hash", "hash-aaa", _SID)
    SessionManager.set("messages", [{"msg_id": "m1", "documents": docs}], _SID)
    rp.note_stream_references(_SID, "m1", docs, [], extractor=slow)
    future = rp._PREWARM_FUTURES[sig]

    SessionManager.reset_conversation(_SID)
    SessionManager.set(
        "pdf_annotations",
        {"file_hash": "hash-aaa", "annotations": [{"origin": "TURN2"}]},
        _SID,
    )
    gate.set()
    future.result(timeout=5)
    time.sleep(0.05)

    stored = SessionManager.get("pdf_annotations", None, _SID)
    assert stored["annotations"] == [{"origin": "TURN2"}]


def test_citations_arriving_after_sources_drive_the_highlight() -> None:
    """The prewarm snapshot must use the span that arrives with citations."""
    from common.utils import extract_annotations_from_docs

    words = [
        (0.0, 0.0, 10.0, 10.0, "Unrelated"),
        (11.0, 0.0, 20.0, 10.0, "opening"),
        (21.0, 0.0, 30.0, 10.0, "text"),
        (100.0, 0.0, 110.0, 10.0, "Measured"),
        (111.0, 0.0, 120.0, 10.0, "42"),
        (121.0, 0.0, 135.0, 10.0, "percent"),
    ]
    docs: list[dict[str, Any]] = [
        {
            "page_content": "Unrelated opening text Measured 42 percent",
            "metadata": {
                "doc_id": "d1",
                "page": 1,
                "file_hash": "hash-span",
                "word_coords": words,
            },
        }
    ]
    cits = [{"doc_id": "d1", "page": 1, "text_span": "Measured 42 percent"}]
    gate = threading.Event()

    def blocked(snapshot: list[Any]) -> list[dict[str, Any]]:
        gate.wait(timeout=5)
        return extract_annotations_from_docs(snapshot)

    SessionManager.set("pdf_file_path", "C:/docs/report.pdf", _SID)
    SessionManager.set("file_hash", "hash-span", _SID)
    SessionManager.set("messages", [{"msg_id": "m-span", "documents": docs}], _SID)
    rp.note_stream_references(_SID, "m-span", docs, [], extractor=blocked)
    rp.note_stream_references(_SID, "m-span", docs, cits, extractor=blocked)

    gate.set()
    deadline = time.monotonic() + 5.0
    stored = SessionManager.get("pdf_annotations", None, _SID)
    while time.monotonic() < deadline and not (
        isinstance(stored, dict) and stored.get("annotations")
    ):
        time.sleep(0.01)
        stored = SessionManager.get("pdf_annotations", None, _SID)
    assert isinstance(stored, dict)
    assert min(item["x"] for item in stored["annotations"]) >= 100.0


def test_callback_accepts_legacy_list_payload() -> None:
    """A legacy list payload must be replaced, not crash the callback."""
    SessionManager.set("pdf_annotations", [{"page": 1, "rects": [(0, 0, 1, 1)]}], _SID)
    callback = rp._make_prewarm_done_callback(_SID, "sig", "hash-aaa")
    future = Future[list[dict[str, Any]]]()
    future.set_result([{"origin": "NEW_ANN"}])

    callback(future)

    stored = SessionManager.get("pdf_annotations", None, _SID)
    assert stored["annotations"][0]["origin"] == "NEW_ANN"
