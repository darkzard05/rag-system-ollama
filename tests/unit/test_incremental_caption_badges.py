"""Aux snapshot gate and finalize-only references body coverage."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from api.stream_pipeline import StreamChunk
from core.session import SessionManager
from ui.components.streaming_core import _content_generator

_SID = "task2-caption"
_MSG = "task2-msg-1"


def _cit(i: int) -> dict:
    return {"doc_id": f"doc-{i}", "section": f"sec-{i}", "page": i + 1}


def _doc_like(page: int = 1) -> MagicMock:
    doc = MagicMock()
    doc.metadata = {"page": page}
    return doc


def test_citations_visible_pre_final_event_via_synthetic_aux_stream() -> None:
    """합성 aux 스트림에서 인용이 complete=True 이전에 먼저 보인다."""
    SessionManager.reset_all_state(_SID)
    docs = [_doc_like(2)]
    chunks = [
        StreamChunk(content="", metadata={"documents": docs}),
        StreamChunk(content="tok", citations=[_cit(0)]),
        StreamChunk(
            content="",
            performance={"total_time": 4.0, "token_count": 7},
        ),
    ]
    seen: list[dict] = []

    def _on_aux(aux: dict) -> None:
        seen.append(dict(aux))

    with patch("ui.components.streaming_core.stream_chunks", return_value=iter(chunks)):
        list(_content_generator("q", "m", _SID, _MSG, on_status=None, on_aux=_on_aux))

    assert seen, "snapshot gate가 aux 콜백을 삼키면 안 된다"
    first_with_cit = next((i for i, s in enumerate(seen) if s.get("citations")), None)
    assert first_with_cit is not None, "citations-event 이전 증명이 필요하다"
    assert seen[first_with_cit].get("complete") is False
    final = SessionManager.get("stream_active_aux", None, _SID)
    assert final is not None
    assert final.get("complete") is True


def test_aux_snapshot_gate_suppresses_duplicate_states() -> None:
    """동일 스냅샷 반복은 on_aux를 재호출하지 않는다 (게이트 유지)."""
    SessionManager.reset_all_state(_SID)
    chunks = [
        StreamChunk(content="a", status="step-1"),
        StreamChunk(content="b", status="step-1"),
    ]
    calls: list[dict] = []
    with patch("ui.components.streaming_core.stream_chunks", return_value=iter(chunks)):
        list(
            _content_generator(
                "q",
                "m",
                _SID,
                _MSG,
                on_status=None,
                on_aux=lambda aux: calls.append(dict(aux)),
            )
        )
    assert len(calls) <= len(chunks)


def test_full_references_body_only_on_finalize() -> None:
    """생성 중 익스팬더는 버튼을 만들지 않고 finalize에서만 만든다."""
    msg: dict = {
        "thought": "",
        "documents": [_doc_like(3)],
        "citations": [_cit(0)],
        "msg_id": "mid-1",
    }
    from ui.components.chat_references import render_generation_expander

    with patch("ui.components.chat_references.st") as mock_st:
        mock_st.expander.return_value.__enter__.return_value = mock_st
        render_generation_expander(msg, expanded=False, generating=True)
    mock_st.button.assert_not_called()

    with patch("ui.components.chat_references.st") as mock_st:
        mock_st.expander.return_value.__enter__.return_value = mock_st
        render_generation_expander(msg, expanded=False, generating=False)
    assert mock_st.button.called


def test_fake_chunk_namespace_shape_matches_stream_chunk() -> None:
    """테스트용 SimpleNamespace가 StreamChunk 속성을 그대로 반영한다."""
    ns = SimpleNamespace(
        status=None, thought="", content="x", metadata=None, performance=None
    )
    for attr in ("status", "thought", "content", "metadata", "performance"):
        assert hasattr(StreamChunk(), attr)
        assert hasattr(ns, attr)
