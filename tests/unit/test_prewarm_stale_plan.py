"""Stale prewarm plans must not survive citation clearing or document swaps.

Sequence mirrors a regenerated answer whose final citations are empty:
sources -> citations_add (span Alpha) -> final citations=[]. The bypass in
note_stream_references used to return the Alpha plan unchanged, and adopt
judged by documents alone, so the Alpha span was stamped as final.
"""

from __future__ import annotations

import time
from concurrent.futures import Future
from typing import Any

import pytest

from core.session import SessionManager
from ui.components import reference_plan as rp
from ui.components import streaming as stream_mod

_SID = "prewarm-stale-plan"
_DOCS = [
    {
        "page_content": "Alpha evidence Beta evidence",
        "metadata": {"doc_id": "d1", "page": 3},
    }
]
_CIT_A = [{"doc_id": "d1", "page": 3, "text_span": "Alpha evidence"}]


@pytest.fixture(autouse=True)
def _reset_registries():
    with rp._registry_lock:
        rp._ACTIVE_PLANS.clear()
        rp._PREWARM_FUTURES.clear()
        rp._PREWARM_FILE_HASH.clear()
        rp._PREWARM_PLAN_HASH.clear()
        rp._PREWARM_CALLBACK_ATTACHED.clear()
    rp._DOCS_SIG_CACHE.clear()
    SessionManager.reset_all_state(_SID)
    SessionManager.set("pdf_file_path", "C:/docs/report.pdf", _SID)
    SessionManager.set("file_hash", "hash-stale", _SID)
    yield
    with rp._registry_lock:
        rp._ACTIVE_PLANS.clear()
        rp._PREWARM_FUTURES.clear()
        rp._PREWARM_FILE_HASH.clear()
        rp._PREWARM_PLAN_HASH.clear()
        rp._PREWARM_CALLBACK_ATTACHED.clear()
    SessionManager.reset_all_state(_SID)


def _wait_for(predicate, timeout: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return predicate()


def test_note_bypass_does_not_reuse_plan_after_citations_cleared():
    calls: list[str] = []

    def extractor(snapshot):
        span = snapshot[0]["metadata"].get("grounded_span", "<none>")
        calls.append(span)
        return [{"page": 3, "origin_span": span}]

    plan1 = rp.note_stream_references(_SID, "m1", _DOCS, _CIT_A, extractor=extractor)
    assert plan1 is not None
    assert _wait_for(lambda: bool(calls))

    plan2 = rp.note_stream_references(_SID, "m1", _DOCS, [], extractor=extractor)
    assert plan2 is not None
    assert plan2 is not plan1
    assert plan2.plan_hash != plan1.plan_hash


def test_note_bypass_does_not_reuse_plan_after_document_swap():
    docs_b = [
        {
            "page_content": "Gamma entirely different body",
            "metadata": {"doc_id": "d9", "page": 7},
        }
    ]

    def extractor(snapshot):
        return [{"page": 1}]

    plan_a = rp.note_stream_references(_SID, "m1", _DOCS, [], extractor=extractor)
    assert plan_a is not None
    plan_b = rp.note_stream_references(_SID, "m1", docs_b, [], extractor=extractor)
    assert plan_b is not None
    assert plan_b is not plan_a
    assert plan_b.docs_signature != plan_a.docs_signature


def test_adopt_misses_when_final_citations_differ_from_active_plan():
    plan = rp._build_reference_plan(_DOCS, _CIT_A, "m1")
    future: Future[list[dict[str, Any]]] = Future()
    future.set_result([{"page": 3, "origin_span": "Alpha evidence"}])
    with rp._registry_lock:
        rp._ACTIVE_PLANS[(_SID, "m1")] = plan
        rp._PREWARM_FUTURES[plan.docs_signature] = future

    assert rp.adopt_prewarmed_annotations(_SID, "m1", _DOCS, []) is None

    # Re-register: a matching final citation set still hits.
    with rp._registry_lock:
        rp._ACTIVE_PLANS[(_SID, "m1")] = plan
        rp._PREWARM_FUTURES[plan.docs_signature] = future
    adopted = rp.adopt_prewarmed_annotations(_SID, "m1", _DOCS, _CIT_A)
    assert adopted == [{"page": 3, "origin_span": "Alpha evidence"}]


def test_finalize_does_not_stamp_plan_with_different_citations():
    """Adopt must miss (not stamp) when the active plan's citations differ
    from the persisted final citations, e.g. after a replace cleared them.
    The miss path resubmits the final snapshot in the background instead of
    stamping the previous grounded span as the final answer's evidence."""
    alpha_rects = [{"page": 3, "origin_span": "Alpha evidence"}]
    plan = rp._build_reference_plan(_DOCS, _CIT_A, "m-final")
    future: Future[list[dict[str, Any]]] = Future()
    future.set_result(alpha_rects)
    with rp._registry_lock:
        rp._ACTIVE_PLANS[(_SID, "m-final")] = plan
        rp._PREWARM_FUTURES[plan.docs_signature] = future
        rp._PREWARM_FILE_HASH[plan.docs_signature] = "hash-stale"

    SessionManager.add_message(
        "assistant",
        "answer without citations",
        session_id=_SID,
        msg_id="m-final",
        documents=_DOCS,
        citations=[],
    )

    stream_mod._finalize_pdf_side_effects(_SID, "m-final")

    stored = SessionManager.get("pdf_annotations", None, _SID)
    annotations = stored.get("annotations") if isinstance(stored, dict) else stored
    assert annotations != alpha_rects


def test_finalize_still_adopts_when_citations_present():
    plan = rp._build_reference_plan(_DOCS, _CIT_A, "m2")
    future: Future[list[dict[str, Any]]] = Future()
    rects = [{"page": 3, "x": 0.0, "y": 0.0, "width": 20.0, "height": 10.0}]
    future.set_result(rects)
    with rp._registry_lock:
        rp._ACTIVE_PLANS[(_SID, "m2")] = plan
        rp._PREWARM_FUTURES[plan.docs_signature] = future
        rp._PREWARM_FILE_HASH[plan.docs_signature] = "hash-stale"

    SessionManager.add_message(
        "assistant",
        "answer with citations",
        session_id=_SID,
        msg_id="m2",
        documents=_DOCS,
        citations=_CIT_A,
    )

    stream_mod._finalize_pdf_side_effects(_SID, "m2")

    stored = SessionManager.get("pdf_annotations", None, _SID)
    assert isinstance(stored, dict)
    assert stored["annotations"] == rects


def test_note_bypass_still_hits_for_identical_empty_citations():
    def extractor(snapshot):
        return [{"page": 3}]

    plan1 = rp.note_stream_references(_SID, "m1", _DOCS, [], extractor=extractor)
    plan2 = rp.note_stream_references(_SID, "m1", _DOCS, [], extractor=extractor)
    assert plan1 is not None
    assert plan2 is plan1
