"""A reused prewarm future must still hydrate ``pdf_annotations``.

The real failure: the extraction future is submitted at the ``sources`` event,
but the finalizer's adopt can miss. The finalizer then asks the registry to
note the same references again, which reuses the pending future and returns
without attaching a done callback. Nobody writes the coordinates, so the PDF
never highlights. This test drives that exact production path.
"""

from __future__ import annotations

import time
from typing import Any
from unittest.mock import patch

from core.session import SessionManager
from ui.components.reference_plan import (
    _PREWARM_CALLBACK_ATTACHED,
    _PREWARM_FILE_HASH,
    _PREWARM_FUTURES,
    _PREWARM_PLAN_HASH,
    _docs_signature,
    discard_reference_plan,
    note_stream_references,
)
from ui.components.streaming import _finalize_pdf_side_effects

_SID = "test_prewarm_hydration_reuse"
_MSG = "m-hydration"
_EXPECTED = [{"page": 3, "rects": [(10, 20, 30, 40)]}]


def _docs() -> list[dict[str, Any]]:
    return [
        {
            "page_content": "Elasticsearch dense vector search internals",
            "metadata": {
                "doc_id": "doc-a",
                "page": 3,
                "source": "C:/docs/report.pdf",
                "file_hash": "hash-aaa",
                "current_section": "Retrieval",
            },
        }
    ]


def _cits() -> list[dict[str, Any]]:
    return [
        {
            "doc_id": "doc-a",
            "page": 3,
            "section": "Retrieval",
            "text_span": "dense vector search",
        }
    ]


def test_reused_prewarm_future_hydrates_pdf_annotations() -> None:
    """Given a pending prewarm / When adopt misses / Then coordinates still land."""
    docs = _docs()
    cits = _cits()
    sig = _docs_signature(docs)
    SessionManager.reset_all_state(_SID)
    SessionManager.set("pdf_file_path", "C:/docs/report.pdf", _SID)
    SessionManager.set("file_hash", "hash-aaa", _SID)
    SessionManager.set(
        "messages",
        [
            {
                "msg_id": _MSG,
                "documents": docs,
                "citations": cits,
                "error": None,
            }
        ],
        _SID,
    )
    discard_reference_plan(_SID, _MSG)
    _PREWARM_FUTURES.pop(sig, None)
    _PREWARM_FILE_HASH.pop(sig, None)
    _PREWARM_PLAN_HASH.pop(sig, None)
    _PREWARM_CALLBACK_ATTACHED.clear()

    try:
        # The sources event submits the one and only extraction future.
        note_stream_references(
            _SID, _MSG, docs, cits, extractor=lambda _d: list(_EXPECTED)
        )
        future = _PREWARM_FUTURES[sig]

        # Finalizer sees an adopt miss (no active plan) and re-notes references.
        # That call must not orphan the already-pending future.
        with patch(
            "ui.components.streaming.adopt_prewarmed_annotations",
            return_value=None,
        ):
            _finalize_pdf_side_effects(_SID, _MSG)

        assert future.result(timeout=5) == _EXPECTED
        deadline = time.monotonic() + 5.0
        stored: dict[str, Any] | None = None
        while time.monotonic() < deadline:
            stored = SessionManager.get("pdf_annotations", None, _SID)
            if stored and stored.get("annotations"):
                break
            time.sleep(0.01)
        assert stored is not None, (
            "prewarm completed but no done callback wrote pdf_annotations"
        )
        assert stored["annotations"] == _EXPECTED
    finally:
        discard_reference_plan(_SID, _MSG)
        _PREWARM_FUTURES.pop(sig, None)
        _PREWARM_FILE_HASH.pop(sig, None)
        _PREWARM_PLAN_HASH.pop(sig, None)
        _PREWARM_CALLBACK_ATTACHED.clear()
        SessionManager.reset_all_state(_SID)
