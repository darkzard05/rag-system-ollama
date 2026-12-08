"""Malformed citation batches must never overwrite a good citation list.

Pins defects proven against the streaming consumers and the QA record path:
an ``arr_len`` smaller than the batch it carries truncating a healthy list
to nothing, a non-list final ``citations`` payload fabricating items through
``list(payload)`` consumers, and a regenerated replace carrying an empty
citation list being recorded with the previous pass's stale citations.
"""

from __future__ import annotations

import os
from contextlib import ExitStack
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

os.environ.setdefault("IS_CI_TEST", "true")

from api.stream_pipeline import StreamChunk, chunk_to_stream_events
from ui.components.streaming_core import (
    _merge_citations_add_payload,
    merge_citations_add,
)

_EXISTING = [{"doc_id": "keep", "page": 1, "section": "s", "text_span": "t"}]
_NEW = [{"doc_id": "new", "page": 1, "section": "s", "text_span": "t"}]


def test_non_list_items_batch_preserves_existing() -> None:
    merged = merge_citations_add(list(_EXISTING), items=5, base_index=0, arr_len=0)  # type: ignore[arg-type]

    assert merged == _EXISTING


def test_payload_non_list_items_preserves_existing() -> None:
    merged, _attempt = _merge_citations_add_payload(
        list(_EXISTING),
        {"items": 5, "base_index": 0, "arr_len": 0, "attempt": 1},
        None,
        1,
    )

    assert merged == _EXISTING


def test_arr_len_zero_batch_with_items_preserves_existing() -> None:
    merged = merge_citations_add(
        list(_EXISTING), items=list(_NEW), base_index=1, arr_len=0
    )

    assert merged == _EXISTING


def test_arr_len_smaller_than_batch_end_preserves_existing() -> None:
    merged = merge_citations_add(
        list(_EXISTING), items=list(_NEW), base_index=1, arr_len=1
    )

    assert merged == _EXISTING


def test_negative_arr_len_preserves_existing() -> None:
    merged = merge_citations_add(
        list(_EXISTING), items=list(_NEW), base_index=1, arr_len=-1
    )

    assert merged == _EXISTING


def test_invalid_base_with_zero_arr_len_preserves_existing() -> None:
    merged = merge_citations_add(
        list(_EXISTING), items=list(_NEW), base_index=-1, arr_len=0
    )

    assert merged == _EXISTING


def test_consistent_arr_len_still_truncates_on_shrink() -> None:
    incr = [
        {"doc_id": "a", "page": 1, "section": "s", "text_span": "t"},
        {"doc_id": "b", "page": 1, "section": "s", "text_span": "t"},
        {"doc_id": "c", "page": 1, "section": "s", "text_span": "t"},
    ]
    merged = merge_citations_add(incr, items=[], base_index=0, arr_len=2)

    assert [c["doc_id"] for c in merged] == ["a", "b"]


def test_chunk_to_stream_events_drops_non_list_citations() -> None:
    for bad in ("bad", {"doc_id": "x"}, 42):
        events = chunk_to_stream_events(StreamChunk(citations=bad))  # type: ignore[arg-type]
        assert [e for e in events if e.type == "citations"] == [], bad


def test_chunk_to_stream_events_replace_with_malformed_citations_clears() -> None:
    events = chunk_to_stream_events(
        StreamChunk(content="final", citations="bad", is_replace=True)  # type: ignore[arg-type]
    )
    citations = [e for e in events if e.type == "citations"]

    assert len(citations) == 1
    assert citations[0].payload == {"citations": []}


@pytest.mark.asyncio
async def test_rag_core_records_empty_replace_citations_not_stale() -> None:
    from core.rag_core import RAGSystem

    sid = "batch-hardening-astream"
    rag = RAGSystem(session_id=sid)
    engine = AsyncMock()
    breaker = MagicMock()
    registry = MagicMock()
    registry.get_breaker.return_value = breaker
    manager = MagicMock()
    manager.retrievers._pool = {}
    session_manager = MagicMock()
    session_manager.get.return_value = None
    session_manager.get_messages.return_value = []

    stale = [{"doc_id": "stale-doc", "page": 1}]

    async def fake_stream(*args: Any, **kwargs: Any):
        yield {
            "event": "on_chain_stream",
            "metadata": {},
            "data": {
                "chunk": {
                    "generate": {
                        "response": "first pass",
                        "citations": stale,
                        "confidence": 0.9,
                    }
                }
            },
        }
        yield {
            "event": "on_custom_event",
            "name": "answer_replace",
            "metadata": {},
            "data": {
                "content": "regenerated final",
                "citations": [],
                "regenerated": "under_budget",
            },
        }

    breaker.call_async_stream = lambda *args, **kwargs: fake_stream()
    record = MagicMock()

    with ExitStack() as stack:
        stack.enter_context(patch("core.rag_core.SessionManager", session_manager))
        stack.enter_context(
            patch(
                "core.rag_core.prepare_query_config_or_build",
                AsyncMock(return_value={}),
            )
        )
        stack.enter_context(
            patch.object(rag, "_get_rag_engine", AsyncMock(return_value=engine))
        )
        stack.enter_context(
            patch("core.rag_core.get_circuit_breaker_registry", return_value=registry)
        )
        stack.enter_context(
            patch("core.rag_core.get_resource_manager", return_value=manager)
        )
        stack.enter_context(patch("core.rag_core.record_qa_turn", record))
        gen = await rag.astream("질문")
        _received = [item async for item in gen]

    assert record.await_args is not None or record.call_args is not None
    _args, kwargs = record.call_args
    assert kwargs["citations"] == []
