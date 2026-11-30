"""An authoritative empty citations event must survive API and UI consumers."""

from __future__ import annotations

from unittest.mock import patch

from api.stream_pipeline import StreamChunk, chunk_to_stream_events
from core.session import SessionManager
from ui.components import streaming as streaming_mod
from ui.components import streaming_core as core_mod
from ui.components.streaming import consume_stream_into_message
from ui.components.streaming_core import _AUX_STATE_KEY, _content_generator

_ADD = StreamChunk(
    citations_add={
        "items": [{"doc_id": "d1", "text_span": "unverified"}],
        "base_index": 0,
        "arr_len": 1,
        "attempt": 1,
    }
)
_RESET = StreamChunk(content="", citations=[])


def test_empty_citations_chunk_emits_a_citations_event() -> None:
    events = [e for e in chunk_to_stream_events(_RESET) if e.type == "citations"]
    assert events
    assert events[0].payload == {"citations": []}


def test_parse_failure_reset_clears_persisted_incremental_citations() -> None:
    sid = "authoritative-reset-persist"
    SessionManager.reset_all_state(sid)
    with patch.object(
        streaming_mod, "stream_chunks", return_value=iter([_ADD, _RESET])
    ):
        message = consume_stream_into_message(sid, "q", "m", msg_id="mid-reset")

    assert message is not None
    assert message["citations"] == []


def test_parse_failure_reset_clears_live_aux_citations() -> None:
    sid = "authoritative-reset-aux"
    SessionManager.reset_all_state(sid)
    with patch.object(core_mod, "stream_chunks", return_value=iter([_ADD, _RESET])):
        list(_content_generator("q", "m", sid, "mid-reset-aux"))

    aux = SessionManager.get(_AUX_STATE_KEY, {}, session_id=sid)
    assert aux["citations"] == []
