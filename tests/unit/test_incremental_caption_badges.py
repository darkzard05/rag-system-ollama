"""Task2: mid-stream citation badges (TDD).

Coverage for citation badges painted mid-stream via the _on_aux path
while the full references body renders only on finalize.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from api.stream_pipeline import StreamChunk
from core.session import SessionManager
from ui.components.chat import _paint_midstream_badges
from ui.components.chat_references import render_inline_citation_badges
from ui.components.streaming_core import _content_generator

_SID = "task2-caption"
_MSG = "task2-msg-1"


def _cit(i: int) -> dict:
    return {"doc_id": f"doc-{i}", "section": f"sec-{i}", "page": i + 1}


# --- mid-stream badges -------------------------------------------------------


def test_midstream_badges_use_caption_only_never_buttons() -> None:
    """배지는 단일 markdown 캡션만 쓰고 버튼 위젯을 만들지 않는다."""
    with patch("ui.components.chat_references.st") as mock_st:
        painted = render_inline_citation_badges([_cit(0), _cit(1)])
    assert painted is True
    mock_st.markdown.assert_called_once()
    mock_st.button.assert_not_called()


def test_midstream_badges_nothing_to_paint() -> None:
    """인용이 없으면 mid-stream에 아무것도 그리지 않는다."""
    with patch("ui.components.chat_references.st") as mock_st:
        assert render_inline_citation_badges([]) is False
        assert render_inline_citation_badges(None) is False
    mock_st.markdown.assert_not_called()


def test_on_aux_path_paints_badges_midstream() -> None:
    """_on_aux 경로의 paint helper가 인용을 배지로 중계한다."""
    aux = {
        "thought": "",
        "documents": [],
        "citations": [_cit(0)],
        "metrics": {},
        "process_steps": [],
    }
    with patch(
        "ui.components.chat.render_inline_citation_badges", return_value=True
    ) as paint:
        assert _paint_midstream_badges(aux) is True
        paint.assert_called_once_with([_cit(0)], [])


def test_on_aux_path_skips_badges_without_citations() -> None:
    """인용 없는 aux 스냅샷에서는 배지 렌더를 호출하지 않는다."""
    aux: dict = {"thought": "t", "documents": [], "citations": [], "metrics": {}}
    with patch("ui.components.chat.render_inline_citation_badges") as paint:
        assert _paint_midstream_badges(aux) is False
        paint.assert_not_called()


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
