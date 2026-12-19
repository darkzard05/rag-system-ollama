"""Turn-future supersession must track identity, not a recycled id() address.

The round-4 fix (``41efa65``) moved ``_PREWARM_CALLBACK_ATTACHED`` onto the
Future object, but ``_PREWARM_TURN_FUTURE`` kept stamping ``id(future)`` and
comparing ``latest != id(fut)``. A recycled CPython address (proven reusable
one allocation apart) then made a real resubmission read as the dead
future's record: no fresh sequence stamp, no supersession guard. This pins
the observable contract through ``note_stream_references``: a resubmission
for the same turn stores the new future itself and stamps a fresh sequence.
"""

from __future__ import annotations

from concurrent.futures import Future
from typing import Any

import pytest

from core.session import SessionManager
from ui.components import reference_plan as rp

_SID = "prewarm-turn-future-identity"


@pytest.fixture(autouse=True)
def _reset_registries():
    with rp._registry_lock:
        for registry in (
            rp._ACTIVE_PLANS,
            rp._PREWARM_FUTURES,
            rp._PREWARM_FILE_HASH,
            rp._PREWARM_PLAN_HASH,
            rp._PREWARM_CALLBACK_ATTACHED,
            rp._PREWARM_TURN_SEQ,
            rp._PREWARM_SESSION_SEQ,
            rp._PREWARM_TURN_FUTURE,
        ):
            registry.clear()
        rp._PREWARM_SUBMIT_SEQ = 0
    rp._DOCS_SIG_CACHE.clear()
    SessionManager.reset_all_state(_SID)
    SessionManager.set("pdf_file_path", "C:/docs/report.pdf", _SID)
    SessionManager.set("file_hash", "hash-identity", _SID)
    yield
    with rp._registry_lock:
        for registry in (
            rp._ACTIVE_PLANS,
            rp._PREWARM_FUTURES,
            rp._PREWARM_FILE_HASH,
            rp._PREWARM_PLAN_HASH,
            rp._PREWARM_CALLBACK_ATTACHED,
            rp._PREWARM_TURN_SEQ,
            rp._PREWARM_SESSION_SEQ,
            rp._PREWARM_TURN_FUTURE,
        ):
            registry.clear()
    SessionManager.reset_all_state(_SID)


def _docs(page: int) -> list[dict[str, Any]]:
    return [
        {
            "page_content": f"evidence set {page}",
            "metadata": {"doc_id": f"d{page}", "page": page},
        }
    ]


def test_resubmission_stores_the_new_future_and_stamps_a_fresh_sequence() -> None:
    first = rp.note_stream_references(
        _SID,
        "m-identity",
        _docs(1),
        [],
        extractor=lambda _d: [{"page": 1}],
    )
    first_future = rp._PREWARM_FUTURES[first.docs_signature]
    seq_after_first = rp._PREWARM_TURN_SEQ[(_SID, "m-identity")]

    second = rp.note_stream_references(
        _SID,
        "m-identity",
        _docs(2),
        [],
        extractor=lambda _d: [{"page": 2}],
    )
    second_future = rp._PREWARM_FUTURES[second.docs_signature]

    try:
        assert second_future is not first_future, "resubmission must replace the future"
        with rp._registry_lock:
            stored = rp._PREWARM_TURN_FUTURE[(_SID, "m-identity")]
            assert stored is second_future, (
                "the turn registry must hold the new future object itself; "
                "an id() stamp would let a recycled address impersonate it"
            )
            assert rp._PREWARM_TURN_SEQ[(_SID, "m-identity")] == seq_after_first + 1, (
                "a genuinely new future must receive a fresh sequence stamp"
            )
    finally:
        for fut in (first_future, second_future):
            if isinstance(fut, Future) and not fut.done():
                fut.cancel()
