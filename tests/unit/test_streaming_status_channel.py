"""T14: 스트리밍 상태 채널(on_status) + 캡션 라이프사이클 단위 테스트.

UX-1/UX-2 수정(T10/T11)이 ``_content_generator`` 에 추가한 ``on_status``
콜백 계약을 검증한다:

- 상태 청크(``status`` 존재 + ``content=""``)는 yield되지 않고 on_status 로만
  보고된다 (콘텐츠 누출 없음).
- 연속으로 동일한 상태 텍스트는 1회만 보고된다 (dedupe).
- 첫 콘텐츠 청크에서 플레이스홀더 상태가 1회 보고된다
  (``streaming_core._STATUS_PLACEHOLDER`` 계약을 미러링).
- ``on_status`` 미지정(기존 4-인자 호출) 시 yield 계약은 불변이다.
- ``_render_streaming_with_write_stream`` 의 상태 캡션은 생성 직후 표시되고
  write_stream 종료(정상/예외/■ 중지) 시 ``status_ph.empty()`` 로 정리되며,
  영속 어시스턴트 메시지는 결합된 답변 텍스트를 담는다.

``test_streaming_raw_json_bridge.py`` 의 ``_FakeSessionManager`` 패턴을 로컬
최소 구현으로 미러링한다. src/ 는 수정하지 않는다.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator
from typing import Any
from unittest.mock import MagicMock, patch

try:
    from streamlit.runtime.scriptrunner_utils.exceptions import StopException
except ImportError:  # pragma: no cover — Streamlit < 1.60 호환
    from streamlit.runtime.scriptrunner import StopException

os.environ.setdefault("IS_CI_TEST", "true")

import ui.components.chat as chat_mod
import ui.components.streaming as streaming_mod
import ui.components.streaming_core as streaming_core_mod
from api.streaming_handler import StreamChunk

_STATUS_A = StreamChunk(content="", status="관련 지식 검색 중...")
_STATUS_B = StreamChunk(content="", status="답변 설계 및 생성 중...")
_CONTENT_1 = StreamChunk(content="안녕")
_CONTENT_2 = StreamChunk(content="하세요")

_ANSWER_TEXT = "안녕하세요"
# First-content status marker now reuses the src placeholder contract
# (streaming_core._STATUS_PLACEHOLDER, currently "").
_FIRST_CONTENT_STATUS = streaming_core_mod._STATUS_PLACEHOLDER


class _FakeSessionManager:
    """``SessionManager`` 의 최소 인메모리 레플리카 (테스트 전용).

    클래스 레벨 ``_store`` 위에서 ``get``/``set``/``add_message``/
    ``get_messages`` 를 동작시키고 ``init_session`` 은 no-op 이다.
    A plain class so a missing method on the double fails the test loudly.
    """

    _store: dict[str, Any] = {}

    @classmethod
    def reset(cls) -> None:
        cls._store = {}

    @classmethod
    def init_session(cls, session_id: str | None = None, **kwargs: Any) -> None:
        return None

    @classmethod
    def get(
        cls,
        key: str,
        default: Any = None,
        session_id: str | None = None,
        **kwargs: Any,
    ) -> Any:
        return cls._store.get(key, default)

    @classmethod
    def set(
        cls, key: str, value: Any, session_id: str | None = None, **kwargs: Any
    ) -> None:
        cls._store[key] = value

    @classmethod
    def add_message(
        cls,
        role: str,
        content: str,
        msg_type: str = "general",
        session_id: str | None = None,
        **kwargs: Any,
    ) -> None:
        message: dict[str, Any] = {
            "msg_id": kwargs.pop("msg_id", str(uuid.uuid4())),
            "role": role,
            "content": content,
            "msg_type": msg_type,
            **kwargs,
        }
        current = cls._store.setdefault("messages", [])
        for index, existing in enumerate(current):
            if existing.get("msg_id") == message["msg_id"]:
                current[index].update(message)
                break
        else:
            current.append(message)

    @classmethod
    def get_messages(cls, session_id: str | None = None) -> list[dict[str, Any]]:
        return list(cls._store.get("messages", []))

    @classmethod
    def get_session_generation(cls, session_id: str | None = None) -> int:
        # Real-surface method: streaming_core captures this at stream start
        # (no probe tolerates its absence). Constant 0 = generation never
        # moved on for these tests.
        return 0

    @classmethod
    def begin_generation_turn(cls, sid: str, *, clear_cancel: bool = False) -> None:
        cls.set("is_generating_answer", True, sid)
        if clear_cancel:
            cls.set("generation_cancel", False, sid)

    @classmethod
    def finish_generation_turn(cls, sid: str) -> None:
        cls.set("is_generating_answer", False, sid)
        cls.set("generation_cancel", False, sid)


def _run_generator(
    chunks: list[StreamChunk],
    *,
    with_on_status: bool = True,
    sid: str = "s",
) -> tuple[list[str], list[str], list[float]]:
    """``_content_generator`` 를 소진하고 (yield, 상태 텍스트, elapsed)를 반환."""
    _FakeSessionManager.reset()
    texts: list[str] = []
    elapsed: list[float] = []

    def _record(text: str, seconds: float) -> None:
        texts.append(text)
        elapsed.append(seconds)

    with (
        patch.object(streaming_core_mod, "stream_chunks", return_value=iter(chunks)),
        patch.object(streaming_core_mod, "SessionManager", _FakeSessionManager),
    ):
        if with_on_status:
            out = list(
                streaming_mod._content_generator(
                    "q", "m", sid, "mid", on_status=_record
                )
            )
        else:
            out = list(streaming_mod._content_generator("q", "m", sid, "mid"))
    return out, texts, elapsed


def test_content_generator_reports_statuses_in_order() -> None:
    """상태 → 콘텐츠 → 상태 → 콘텐츠: yield는 콘텐츠만, 상태는 순서대로 보고."""
    out, texts, elapsed = _run_generator([_STATUS_A, _CONTENT_1, _STATUS_B, _CONTENT_2])

    assert out == ["안녕", "하세요"]
    assert texts == [_STATUS_A.status, _FIRST_CONTENT_STATUS, _STATUS_B.status]
    assert all(isinstance(value, float) for value in elapsed)
    assert elapsed == sorted(elapsed)


def test_content_generator_dedupes_consecutive_identical_statuses() -> None:
    """동일 상태가 연속으로 들어오면 1회만 보고된다."""
    _out, texts, _elapsed = _run_generator([_STATUS_A, _STATUS_A, _STATUS_B])

    assert texts == [_STATUS_A.status, _STATUS_B.status]


def test_content_generator_first_content_switches_to_answer_in_progress() -> None:
    """첫 콘텐츠 청크에서 플레이스홀더 상태가 1회 보고된다."""
    out, texts, _elapsed = _run_generator([_CONTENT_1])

    assert texts == [_FIRST_CONTENT_STATUS]
    assert out == ["안녕"]


def test_content_generator_status_events_do_not_leak_into_content() -> None:
    """상태 전용 청크는 yield되지 않고, 각 상태가 on_status 로 보고된다."""
    out, texts, _elapsed = _run_generator([_STATUS_A, _STATUS_B])

    assert out == []
    assert texts == [_STATUS_A.status, _STATUS_B.status]


def test_content_generator_without_on_status_keeps_existing_contract() -> None:
    """on_status 없이(4-인자) 호출해도 yield 계약은 불변이다."""
    out, texts, _elapsed = _run_generator(
        [_STATUS_A, _CONTENT_1, _STATUS_B, _CONTENT_2], with_on_status=False
    )

    assert out == ["안녕", "하세요"]
    assert "".join(out) == _ANSWER_TEXT
    assert texts == []


def _join_stream(gen: Iterator[str]) -> str:
    """실제 ``st.write_stream`` 계약: 제너레이터를 소진해 전체 텍스트 반환."""
    return "".join(gen)


def _make_fake_st() -> MagicMock:
    """write_stream 이 제너레이터를 소진하는 최소 Streamlit 하네스."""
    fake_st = MagicMock()
    fake_st.write_stream.side_effect = _join_stream
    status_mock = MagicMock()
    thought_mock = MagicMock()
    call_count = [0]

    def _empty_mock() -> MagicMock:
        if call_count[0] == 0:
            call_count[0] += 1
            return status_mock
        return thought_mock

    fake_st.empty.side_effect = _empty_mock
    fake_st.empty.return_value = status_mock
    return fake_st


def test_status_caption_created_and_cleared_around_write_stream() -> None:
    """상태 캡션은 생성 직후 표시 → on_status로 갱신 → finally에서 정리된다.

    또한 영속화된 어시스턴트 메시지 내용이 결합된 답변 텍스트와 일치함을
    검증한다 (영속 계약 불변).
    """
    _FakeSessionManager.reset()
    fake = _FakeSessionManager()
    fake_st = _make_fake_st()
    chunks = [_STATUS_A, _CONTENT_1, _STATUS_B, _CONTENT_2]

    from ui.strings import set_lang

    # Initial caption is locale-driven: render under ko to pin the Korean text.
    set_lang("ko")
    try:
        with (
            patch.object(
                streaming_core_mod, "stream_chunks", return_value=iter(chunks)
            ),
            patch.object(streaming_core_mod, "SessionManager", fake),
            patch.object(chat_mod, "st", fake_st),
            patch.object(chat_mod, "render_generation_expander", MagicMock()),
            patch.object(chat_mod, "SessionManager", fake),
        ):
            chat_mod._render_streaming_with_write_stream({"msg_id": "mid"}, "s", "질문")
    finally:
        set_lang("en")

    status_ph = fake_st.empty.return_value
    captions = [call.args[0] for call in status_ph.caption.call_args_list if call.args]
    assert len(captions) > 0
    # Every live repaint carries a phase label, including the empty placeholder
    # emitted on the first content chunk and the pre-final silence. The final
    # completion line uses ✓ marks and is not a live repaint.
    live_captions = [text for text in captions if text.endswith("▍")]
    assert live_captions
    assert all("▸" in text for text in live_captions)
    # Phase labels resolve per call for the active locale: rendered under ko,
    # so the Korean label is expected (locale-reactive, not import-bound).
    assert any("▸ 답변 생성" in text for text in captions)
    # finally 블록에서 상태 1줄이 완료형으로 확정 유지되므로 empty() 대신 캡션이 마지막이어야 한다.
    assert status_ph.method_calls[-1][0] == "caption"

    messages = fake.get_messages()
    assert len(messages) == 1
    assert messages[0]["role"] == "assistant"
    assert messages[0]["content"] == _ANSWER_TEXT
    assert messages[0]["msg_id"] == "mid"


def test_phase_caption_follows_locale_switch_mid_stream() -> None:
    """스트리밍 중 언어 전환 시 위상 캡션 라벨이 새 로케일을 따른다.

    ``_proc_phase_caption`` 이 호출 시점의 활성 로케일로 라벨을 해석하는지
    검증한다 (import 시점 바인딩 회귀 방지).
    """
    from ui.strings import set_lang

    set_lang("ko")
    try:
        ko_caption = chat_mod._proc_phase_caption("답변 설계 및 생성 중...", 3.0)
    finally:
        set_lang("en")
    en_caption = chat_mod._proc_phase_caption("Answer response streaming...", 3.0)

    assert "▸ 답변 생성" in ko_caption
    assert "▸ Answer Generation" in en_caption
    assert ko_caption != en_caption


def test_content_generator_calls_on_aux_only_on_changes() -> None:
    """aux-state가 실제로 바뀐 청크에서만 on_aux가 호출된다.

    변경 없는 청크(동일 documents 반복)와 content-only 청크에서는 추가
    호출이 없고, on_aux 유무가 yield 내용을 바꾸지 않는다 (계약 불변).
    """
    _FakeSessionManager.reset()
    called: list[dict[str, Any]] = []

    chunks = [
        StreamChunk(content="", thought="생각 중"),
        StreamChunk(content="", metadata={"documents": [{"doc_id": "d1"}]}),
        StreamChunk(content="", status="관련 지식 검색 중..."),
        StreamChunk(content="", metadata={"documents": [{"doc_id": "d1"}]}),
        StreamChunk(content="본문"),
    ]
    with (
        patch.object(streaming_core_mod, "stream_chunks", return_value=iter(chunks)),
        patch.object(streaming_core_mod, "SessionManager", _FakeSessionManager),
    ):
        out = list(
            streaming_mod._content_generator("q", "m", "s", "mid", on_aux=called.append)
        )

    # thought / documents / process_steps 변화 → 3회 호출.
    assert len(called) == 3
    assert called[0]["thought"] == "생각 중"
    assert called[1]["documents"] == [{"doc_id": "d1"}]
    assert called[2]["process_steps"] == ["관련 지식 검색 중..."]
    # content-only 청크는 aux 변화가 없어 on_aux 미호출, content만 yield된다.
    assert out == ["본문"]
    assert called[2]["complete"] is False


def test_short_thought_arriving_after_status_reaches_on_aux() -> None:
    """A sub-50-character thought still reaches the live panel when it arrives late."""
    _FakeSessionManager.reset()
    called: list[dict[str, Any]] = []
    chunks = [
        StreamChunk(content="", status="관련 지식 검색 중..."),
        StreamChunk(content="", thought="짧은 생각"),
        StreamChunk(content="본문"),
    ]
    with (
        patch.object(streaming_core_mod, "stream_chunks", return_value=iter(chunks)),
        patch.object(streaming_core_mod, "SessionManager", _FakeSessionManager),
    ):
        list(
            streaming_mod._content_generator("q", "m", "s", "mid", on_aux=called.append)
        )

    assert any(item.get("thought") == "짧은 생각" for item in called), (
        "late short thought never reached the live thinking panel"
    )


def test_stop_exception_persists_partial_answer() -> None:
    """■ 중지(StopException) 시 부분 응답이 cancelled=True로 영속되고 rerun된다.

    신 계약: ``_render_streaming_with_write_stream`` 의 바깥 ``except
    BaseException`` 이 ■ 중지를 포착해 부분 응답을 영속화한 뒤 ``st.rerun()``
    으로 확정 렌더하므로 ``StopException`` 은 재발생하지 않는다.
    제너레이터 ``finally`` 가 ``_AUX_STATE_KEY`` 에 ``content`` 를 기록한 뒤
    ``StopException`` 이 ``st.write_stream`` 에서 전파되는 시나리오를 가장한다.
    """
    _FakeSessionManager.reset()
    fake = _FakeSessionManager()
    partial_text = "부분 답변"
    # 제너레이터 finally가 기록한 aux_state 가장 — content 포함
    fake.set(
        streaming_mod._AUX_STATE_KEY,
        {
            "content": partial_text,
            "thought": "",
            "documents": [],
            "metrics": {},
            "citations": [],
            "process_steps": [],
        },
        "s",
    )
    fake_st = MagicMock()
    fake_st.write_stream.side_effect = StopException

    with (
        patch.object(streaming_core_mod, "SessionManager", fake),
        patch.object(chat_mod, "SessionManager", fake),
        patch.object(chat_mod, "st", fake_st),
        patch.object(chat_mod, "render_generation_expander", MagicMock()),
    ):
        chat_mod._render_streaming_with_write_stream({"msg_id": "mid"}, "s", "질문")

    # StopException은 재발생하지 않고 st.rerun()으로 확정 렌더한다.
    fake_st.rerun.assert_called_once_with()

    messages = fake.get_messages()
    assert len(messages) == 1
    assert messages[0]["role"] == "assistant"
    assert messages[0]["content"] == partial_text
    assert messages[0]["cancelled"] is True
    assert messages[0]["msg_id"] == "mid"
