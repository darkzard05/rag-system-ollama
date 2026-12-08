"""UI citation boundaries must reject malformed pages/payloads safely.

Pins defects proven against the real UI modules: ``coerce_page`` accepting
scientific-notation, underscore, and precision-loss string pages that render
and jump to pages nobody cited; ``_page_scoped_annotations`` truncating
non-integer pages to page 1 and crashing on ``inf``; malformed annotation
entries reaching the full-document ``pdf_viewer`` fallback unvalidated;
top-level non-list ``citations``/``documents`` crashing reference rendering;
a stale earlier turn's prewarm overwriting a newer turn's highlights; and a
pending prewarm recreating highlights after the document pointer is cleared.
"""

from __future__ import annotations

import sys
import types
from collections.abc import Callable
from concurrent.futures import Future
from pathlib import Path
from typing import Any
from unittest import mock

import pymupdf
import pytest

import ui.components.viewer as viewer_mod
from core.session import SessionManager
from ui.components import chat_references
from ui.components import reference_plan as rp
from ui.components.chat import _final_status_line
from ui.components.common import coerce_page
from ui.components.viewer import _page_scoped_annotations, render_pdf_viewer

_DOCS = [{"page_content": "chunk", "metadata": {"doc_id": "a", "page": 2}}]


@pytest.mark.parametrize(
    "raw",
    ["1.0000000000000001", "1e3", "1_0", "1.5", "abc", "", "  ", "9" * 5000],
)
def test_coerce_page_rejects_non_integer_strings(raw: str) -> None:
    assert coerce_page(raw) is None


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (1, 1),
        (7, 7),
        ("3", 3),
        (" 4 ", 4),
        ("2.0", 2),
        (2.0, 2),
        (0, None),
        (-2, None),
        (True, None),
        (1.5, None),
    ],
)
def test_coerce_page_accepts_only_integer_forms(raw: Any, expected: Any) -> None:
    assert coerce_page(raw) == expected


def test_reference_view_falls_back_to_doc_page_for_malformed_citation_page() -> None:
    entries, _ = chat_references.ordered_reference_view(
        _DOCS, [{"doc_id": "a", "page": "1e3", "section": "s", "text_span": "x"}]
    )
    assert [e["page"] for e in entries] == [2]


def test_page_scoped_annotations_drop_non_integer_pages_without_crashing() -> None:
    annotations = [
        {"page": 1.5, "x": 0.0},
        {"page": 1.9, "x": 0.0},
        {"page": True, "x": 0.0},
        {"page": float("inf"), "x": 0.0},
        {"page": float("nan"), "x": 0.0},
        {"page": 1, "x": 9.0, "y": 9.0, "width": 1.0, "height": 1.0},
    ]

    scoped = _page_scoped_annotations(annotations, 1)

    assert len(scoped) == 1
    assert scoped[0]["x"] == 9.0


def _ensure_pdf_viewer_module(
    monkeypatch: pytest.MonkeyPatch, stub: Callable[..., None]
) -> Any:
    try:
        import streamlit_pdf_viewer
    except ImportError:
        module = types.ModuleType("streamlit_pdf_viewer")
        module.__dict__["pdf_viewer"] = stub
        sys.modules["streamlit_pdf_viewer"] = module
        return module
    monkeypatch.setattr(streamlit_pdf_viewer, "pdf_viewer", stub)
    return streamlit_pdf_viewer


def test_render_fallback_filters_malformed_annotations(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = str(tmp_path / "sample.pdf")
    doc = pymupdf.open()
    doc.new_page(width=595, height=842)
    doc.new_page(width=595, height=842)
    doc.save(path)
    doc.close()
    valid = {"page": 2, "x": 1.0, "y": 2.0, "width": 3.0, "height": 4.0}
    SessionManager.set(
        "pdf_annotations",
        [
            None,
            {},
            {"page": 1.5, "x": 0.0, "y": 0.0, "width": 1.0, "height": 1.0},
            {"page": True, "x": 0.0, "y": 0.0, "width": 1.0, "height": 1.0},
            {"page": float("inf"), "x": 0.0, "y": 0.0, "width": 1.0, "height": 1.0},
            {"page": 2, "x": float("inf"), "y": 0.0, "width": 1.0, "height": 1.0},
            {"page": 2, "x": 0.0, "y": 0.0, "width": -5.0, "height": 1.0},
            dict(valid),
        ],
    )
    calls: dict[str, Any] = {}

    def stub(**kwargs: Any) -> None:
        calls.update(kwargs)

    _ensure_pdf_viewer_module(monkeypatch, stub)
    monkeypatch.setattr(viewer_mod, "_get_pdf_page_bytes", lambda p, h, pg: b"")
    monkeypatch.setattr(viewer_mod, "_get_pdf_bytes", lambda p: b"FULL")
    render_pdf_viewer(path, 2, "hash123")

    assert calls["annotations"] == [valid]


def test_ordered_reference_view_tolerates_non_list_payloads() -> None:
    cit = {"doc_id": "a", "page": 3, "section": "s", "text_span": "x"}
    entries, _ = chat_references.ordered_reference_view(1, [cit])  # type: ignore[arg-type]
    assert [e["page"] for e in entries] == [3]

    entries, _ = chat_references.ordered_reference_view(_DOCS, 1)  # type: ignore[arg-type]
    assert [e["page"] for e in entries] == [2]

    entries, page_to_excerpt = chat_references.ordered_reference_view(1, 1)  # type: ignore[arg-type]
    assert entries == []
    assert page_to_excerpt == {}


def test_render_reference_list_tolerates_non_list_payloads() -> None:
    with mock.patch.object(chat_references, "st") as mock_st:
        assert (
            chat_references.render_reference_list("m", 1, 1) is False  # type: ignore[arg-type]
        )
        rendered = chat_references.render_reference_list(
            "m-valid",
            1,  # type: ignore[arg-type]
            [{"doc_id": "a", "page": 3, "text_span": "excerpt"}],
        )
    assert rendered is True
    assert mock_st.button.call_count >= 1


def test_final_status_line_tolerates_non_list_citations() -> None:
    assert _final_status_line([], 1, None) == ""  # type: ignore[arg-type]
    assert _final_status_line([], "bad", None) == ""  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Prewarm lifecycle: cross-turn and document-clear guards
# ---------------------------------------------------------------------------

_PREWARM_SID = "ui-boundary-prewarm"
_PREWARM_DOCS = [
    {
        "page_content": "shared chunk",
        "metadata": {"doc_id": "doc1", "page": 1, "file_hash": "h1"},
    }
]


@pytest.fixture(autouse=True)
def _reset_prewarm_registries() -> Any:
    with rp._registry_lock:
        rp._ACTIVE_PLANS.clear()
        rp._PREWARM_FUTURES.clear()
        rp._PREWARM_FILE_HASH.clear()
        rp._PREWARM_PLAN_HASH.clear()
        rp._PREWARM_TURN_HASH.clear()
        rp._PREWARM_TURN_FUTURE.clear()
        rp._PREWARM_TURN_SEQ.clear()
        rp._PREWARM_SESSION_SEQ.clear()
        rp._PREWARM_CALLBACK_ATTACHED.clear()
    rp._DOCS_SIG_CACHE.clear()
    SessionManager.reset_all_state(_PREWARM_SID)
    SessionManager.init_session(_PREWARM_SID)
    SessionManager.set("pdf_file_path", "dummy.pdf", session_id=_PREWARM_SID)
    SessionManager.set("file_hash", "h1", session_id=_PREWARM_SID)
    yield
    with rp._registry_lock:
        rp._ACTIVE_PLANS.clear()
        rp._PREWARM_FUTURES.clear()
        rp._PREWARM_FILE_HASH.clear()
        rp._PREWARM_PLAN_HASH.clear()
        rp._PREWARM_TURN_HASH.clear()
        rp._PREWARM_TURN_FUTURE.clear()
        rp._PREWARM_TURN_SEQ.clear()
        rp._PREWARM_SESSION_SEQ.clear()
        rp._PREWARM_CALLBACK_ATTACHED.clear()
    SessionManager.reset_all_state(_PREWARM_SID)


def _ann(marker: str) -> dict[str, Any]:
    return {
        "page": 1,
        "x": 1.0,
        "y": 1.0,
        "width": 10.0,
        "height": 10.0,
        "marker": marker,
    }


def _markers() -> list[Any]:
    raw = SessionManager.get("pdf_annotations", None, _PREWARM_SID)
    anns = raw.get("annotations") if isinstance(raw, dict) else raw
    return [a.get("marker") for a in anns or [] if isinstance(a, dict)]


def test_stale_earlier_turn_prewarm_does_not_overwrite_newer_turn() -> None:
    for msg_id in ("msgA", "msgB"):
        SessionManager.add_message(
            role="assistant",
            content="a",
            msg_type="general",
            msg_id=msg_id,
            thought="",
            documents=[],
            metrics={},
            citations=[],
            session_id=_PREWARM_SID,
        )
    futures: list[Future[list[dict[str, Any]]]] = []

    def fake_submit(coro: Any) -> Future[list[dict[str, Any]]]:
        fut: Future[list[dict[str, Any]]] = Future()
        futures.append(fut)
        coro.close()
        return fut

    cits_a = [{"doc_id": "doc1", "page": 1, "section": "s", "text_span": "alpha"}]
    cits_b = [{"doc_id": "doc1", "page": 1, "section": "s", "text_span": "beta"}]
    with mock.patch("common.async_worker.AsyncWorker") as worker:
        worker.return_value.submit.side_effect = fake_submit
        rp.note_stream_references(_PREWARM_SID, "msgA", _PREWARM_DOCS, cits_a)
        rp.note_stream_references(_PREWARM_SID, "msgB", _PREWARM_DOCS, cits_b)
        stale, newer = futures
        newer.set_result([_ann("B-newer")])
        assert _markers() == ["B-newer"]
        stale.set_result([_ann("A-stale")])

    assert _markers() == ["B-newer"]


def test_pending_prewarm_does_not_recreate_annotations_after_document_cleared() -> None:
    SessionManager.add_message(
        role="assistant",
        content="a",
        msg_type="general",
        msg_id="msgA",
        thought="",
        documents=[],
        metrics={},
        citations=[],
        session_id=_PREWARM_SID,
    )
    futures: list[Future[list[dict[str, Any]]]] = []

    def fake_submit(coro: Any) -> Future[list[dict[str, Any]]]:
        fut: Future[list[dict[str, Any]]] = Future()
        futures.append(fut)
        coro.close()
        return fut

    cits = [{"doc_id": "doc1", "page": 1, "section": "s", "text_span": "x"}]
    with mock.patch("common.async_worker.AsyncWorker") as worker:
        worker.return_value.submit.side_effect = fake_submit
        rp.note_stream_references(_PREWARM_SID, "msgA", _PREWARM_DOCS, cits)
        SessionManager.set("pdf_annotations", [], session_id=_PREWARM_SID)
        SessionManager.set("pdf_file_path", None, session_id=_PREWARM_SID)
        futures[0].set_result([_ann("STALE")])

    assert SessionManager.get("pdf_annotations", None, _PREWARM_SID) == []
