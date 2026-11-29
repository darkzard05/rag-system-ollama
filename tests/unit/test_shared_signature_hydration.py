"""Two sessions with the same PDF must keep their own citation highlights."""

from __future__ import annotations

import threading
import time
from typing import Any

import pytest

from core.session import SessionManager
from ui.components import reference_plan as rp
from ui.components.reference_plan import _DOCS_SIG_CACHE

_DOC: list[dict[str, Any]] = [
    {
        "page_content": "Alpha beta gamma delta.",
        "metadata": {
            "doc_id": "d1",
            "page": 1,
            "file_hash": "hash-shared-signature",
            "word_coords": [(0.0, 0.0, 10.0, 10.0, "Alpha")],
        },
    }
]
_SPANS = {
    "sess-a": "Alpha beta",
    "sess-b": "gamma delta",
}
_SIDS = tuple(_SPANS)


@pytest.fixture(autouse=True)
def _isolated() -> None:
    with rp._registry_lock:
        rp._ACTIVE_PLANS.clear()
        rp._PREWARM_FUTURES.clear()
        rp._PREWARM_FILE_HASH.clear()
        rp._PREWARM_PLAN_HASH.clear()
        rp._PREWARM_CALLBACK_ATTACHED.clear()
    _DOCS_SIG_CACHE.clear()
    for sid in _SIDS:
        SessionManager.reset_all_state(sid)
    yield
    with rp._registry_lock:
        rp._ACTIVE_PLANS.clear()
        rp._PREWARM_FUTURES.clear()
        rp._PREWARM_FILE_HASH.clear()
        rp._PREWARM_PLAN_HASH.clear()
        rp._PREWARM_CALLBACK_ATTACHED.clear()
    _DOCS_SIG_CACHE.clear()
    for sid in _SIDS:
        SessionManager.reset_all_state(sid)


def test_both_sessions_hydrate_after_the_shared_future_is_overwritten() -> None:
    """A later plan for another session must not discard the first callback."""
    gates = {sid: threading.Event() for sid in _SIDS}
    snapshots: dict[str, str] = {}

    def extractor(sid: str):
        def _extract(_snapshot: list[dict[str, Any]]) -> list[dict[str, Any]]:
            gates[sid].wait(timeout=5)
            snapshots[sid] = str(_snapshot[0]["metadata"].get("grounded_span"))
            return [{"origin": sid}]

        return _extract

    futures: dict[str, Any] = {}
    for sid in _SIDS:
        SessionManager.set("pdf_file_path", "C:/docs/shared.pdf", sid)
        SessionManager.set("file_hash", "hash-shared-signature", sid)
        SessionManager.set(
            "messages",
            [{"msg_id": "m1", "documents": _DOC}],
            sid,
        )
        plan = rp.note_stream_references(
            sid,
            "m1",
            _DOC,
            [{"doc_id": "d1", "page": 1, "text_span": _SPANS[sid]}],
            extractor=extractor(sid),
        )
        assert plan is not None
        with rp._registry_lock:
            futures[sid] = rp._PREWARM_FUTURES[plan.docs_signature]

    gates["sess-a"].set()
    futures["sess-a"].result(timeout=5)
    gates["sess-b"].set()
    futures["sess-b"].result(timeout=5)

    deadline = time.monotonic() + 5.0
    stored: dict[str, Any] = {}
    while time.monotonic() < deadline:
        stored = {
            sid: SessionManager.get("pdf_annotations", None, sid) for sid in _SIDS
        }
        if all(
            isinstance(item, dict) and item.get("annotations")
            for item in stored.values()
        ):
            break
        time.sleep(0.01)

    assert snapshots == _SPANS
    assert stored["sess-a"]["annotations"] == [{"origin": "sess-a"}]
    assert stored["sess-b"]["annotations"] == [{"origin": "sess-b"}]
