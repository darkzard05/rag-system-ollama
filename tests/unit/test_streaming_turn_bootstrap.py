"""Streaming turn bootstrap contract across all three chat entry points.

Every path that starts an answer must produce the same streaming placeholder and
the same three generation flags. The retry path deliberately omits the perf
clock; the sample-question and submit paths record it.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import ui.components.chat as chat
from core.session import SessionManager

SID = "stream-turn-bootstrap-test"


def _reset_session() -> None:
    SessionManager.reset_all_state(SID)
    SessionManager.set_session_id(SID)
    SessionManager.set("last_uploaded_file_name", "doc.pdf", SID)
    SessionManager.set("pdf_processed", True, SID)
    SessionManager.set("rag_engine", object(), SID)
    SessionManager.set("is_building_rag", False, SID)
    SessionManager.set("needs_rag_rebuild", False, SID)
    SessionManager.set("needs_qa_chain_update", False, SID)


def _streaming_turn() -> dict:
    turns = [
        m for m in SessionManager.get_messages(SID) if m.get("msg_type") == "streaming"
    ]
    assert len(turns) == 1
    return turns[0]


def _assert_bootstrap(query: str, *, perf_start: float | None) -> str:
    turn = _streaming_turn()
    assert turn["role"] == "assistant"
    assert turn["content"] == ""
    assert turn["query"] == query
    assert turn["thought"] == ""
    assert turn["documents"] == []
    assert turn["metrics"] == {}
    assert turn["citations"] == []
    assert turn["processed_content"] is None
    assert turn["msg_id"]

    assert SessionManager.get("is_generating_answer", False, SID) is True
    assert SessionManager.get("generation_cancel", True, SID) is False
    assert SessionManager.get("active_stream_msg_id", "", SID) == turn["msg_id"]

    if perf_start is None:
        assert SessionManager.get("perf_turn_start", None, SID) is None
        assert SessionManager.get("perf_turn_msg_id", None, SID) is None
    else:
        assert SessionManager.get("perf_turn_start", None, SID) == perf_start
        assert SessionManager.get("perf_turn_msg_id", None, SID) == turn["msg_id"]
    return str(turn["msg_id"])


def test_retry_bootstraps_streaming_turn_without_perf_clock() -> None:
    _reset_session()
    chat._retry_stopped_answer(SID, "  재시도 질문  ")
    _assert_bootstrap("  재시도 질문  ", perf_start=None)


def test_sample_question_bootstraps_streaming_turn_with_perf_clock() -> None:
    _reset_session()
    with (
        patch.object(chat, "_peek_sample_question", return_value="샘플 질문"),
        patch.object(chat, "_consume_sample_question", return_value="샘플 질문"),
        patch.object(chat.time, "perf_counter", return_value=1000.0),
        patch("ui.components.chat.st", MagicMock()),
    ):
        chat.render_chat_input_area()
    _assert_bootstrap("샘플 질문", perf_start=1000.0)


def test_submit_bootstraps_streaming_turn_with_perf_clock() -> None:
    _reset_session()
    mock_st = MagicMock()
    mock_st.chat_input.return_value = "  제출 질문  "
    with (
        patch("ui.components.chat.st", mock_st),
        patch.object(chat.time, "perf_counter", return_value=2000.0),
    ):
        chat.render_chat_input_area()
    _assert_bootstrap("제출 질문", perf_start=2000.0)
    user_turns = [m for m in SessionManager.get_messages(SID) if m["role"] == "user"]
    assert len(user_turns) == 1
    assert user_turns[0]["content"] == "제출 질문"
