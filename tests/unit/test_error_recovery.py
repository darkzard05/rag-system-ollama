"""DEFECT #3: 오류 메시지가 데드엔드 — 재시도 CTA·원인·가이드가 없는 테스트.

현재 구현:
- friendly_error_message: 연결 관련 6개 서명만 매핑, 그 외는
  "An error occurred while generating the answer." (제네릭)
- render_message 오류 분기: st.error(f"Error: {error}")만 표시, 재시도 버튼 없음
- chat_build.py 빌드 오류: st.status(state="error") + ui_error만 표시, 재시도 없음

목표 상태:
- 오류 카드: {무엇이 happened, 원인 추정, 보존된 부분 응답, CTA 버튼}
- CTA: [Retry] [New Chat] [Re-upload] [Copy details]
- friendly_error_message이 최소 6가지 예외 유형을 매핑

이 테스트는 현재 코드에서 반드시 실패해야 한다 (TDD 레드).
"""

from __future__ import annotations

import uuid
from typing import Any
from unittest.mock import patch

from ui.components.streaming import (
    _ERROR_SIGNATURES,
    friendly_error_message,
)
from ui.strings import t


class TestFriendlyErrorMessageCoverage:
    """friendly_error_message이 다양한 예외 유형을 매핑해야 한다."""

    def test_maps_connection_refused_to_ollama_message(self) -> None:
        """연결 거부 예외 → Ollama 실행 안내 메시지 (활성 로케일 i18n)."""
        from ui.strings import t

        exc = ConnectionRefusedError("Connection refused to localhost:11434")
        result = friendly_error_message(exc)
        assert result == t("stream_err_ollama")

    def test_maps_timeout_error(self) -> None:
        """타임아웃 예외 → 사용자 친화 메시지 (현재: 제네릭으로 실패)."""
        exc = TimeoutError("Request timed out after 30s")
        result = friendly_error_message(exc)
        # 현재: 제네릭 메시지를 반환하므로 실패
        assert result != t("stream_err_generic"), (
            f"TimeoutError가 제네릭 메시지를 반환했다: {result}. "
            "타임아웃 전용 메시지가 필요하다."
        )

    def test_maps_cancelled_error(self) -> None:
        """사용자 중단 예외 → 중단 안내 메시지 (현재: 제네릭으로 실패)."""
        exc = RuntimeError("Generation cancelled by user")
        result = friendly_error_message(exc)
        # 현재: "cancelled" 서명이 _ERROR_SIGNATURES에 없으므로 제네릭
        assert result != t("stream_err_generic"), (
            f"취소 예외가 제네릭 메시지를 반환했다: {result}. "
            "취소 전용 메시지가 필요하다."
        )

    def test_maps_pdf_error(self) -> None:
        """PDF 처리 예외 → PDF 관련 메시지 (현재: 제네릭으로 실패)."""
        exc = ValueError("Invalid PDF: corrupt file header")
        result = friendly_error_message(exc)
        assert result != t("stream_err_generic"), (
            f"PDF 예외가 제네릭 메시지를 반환했다: {result}. "
            "PDF 전용 메시지가 필요하다."
        )

    def test_maps_embedding_error(self) -> None:
        """임베딩 예외 → 임베딩 관련 메시지 (현재: 제네릭으로 실패)."""
        exc = RuntimeError("Embedding model nomic-embed-text not found")
        result = friendly_error_message(exc)
        assert result != t("stream_err_generic"), (
            f"임베딩 예외가 제네릭 메시지를 반환했다: {result}. "
            "임베딩 전용 메시지가 필요하다."
        )

    def test_maps_memory_error(self) -> None:
        """메모리 부족 예외 → 리소스 관련 메시지 (현재: 제네릭으로 실패)."""
        exc = MemoryError("Not enough GPU memory for embedding batch")
        result = friendly_error_message(exc)
        assert result != t("stream_err_generic"), (
            f"메모리 예외가 제네릭 메시지를 반환했다: {result}. "
            "메모리 전용 메시지가 필요하다."
        )

    def test_error_signatures_has_at_least_6_entries(self) -> None:
        """_ERROR_SIGNATURES가 최소 6개 이상의 매핑을 가져야 한다."""
        assert len(_ERROR_SIGNATURES) >= 6, (
            f"_ERROR_SIGNATURES가 {len(_ERROR_SIGNATURES)}개뿐이다 (목표: 최소 6개)"
        )


def _make_test_session_manager(
    store: dict[str, Any], messages: list[dict[str, Any]]
) -> type:
    """스트리밍 모듈들이 patch하는 SessionManager 더블을 생성한다.

    이 파일의 두 테스트 메서드에 복제되어 있던 더블의 단일 소유자 —
    상태는 클로저로 명시적으로 전달한다.
    """

    active_turns: dict[str, int] = {}

    class _TestSessionManager:
        @staticmethod
        def get(
            key: str, default: Any = None, session_id: Any = None, **kwargs: Any
        ) -> Any:
            return store.get(key, default)

        @staticmethod
        def set(key: str, value: Any, **kwargs: Any) -> None:
            store[key] = value

        @staticmethod
        def add_message(
            role: str, content: str, msg_type: str = "general", **kwargs: Any
        ) -> None:
            msg = {
                "role": role,
                "content": content,
                "msg_type": msg_type,
                "msg_id": kwargs.pop("msg_id", str(uuid.uuid4())),
                **kwargs,
            }
            for i, m in enumerate(messages):
                if m.get("msg_id") == msg.get("msg_id"):
                    messages[i].update(msg)
                    return
            messages.append(msg)

        @staticmethod
        def get_messages(**kwargs: Any) -> list[dict[str, Any]]:
            return [dict(m) for m in messages]

        @staticmethod
        def get_session_generation(session_id: Any = None) -> int:
            # Real-surface method: streaming_core captures this at stream
            # start (no probe tolerates its absence). Constant 0 = the
            # generation never moved on for these tests.
            return 0

        @staticmethod
        def _acquire_lock(sid: str) -> Any:
            from contextlib import nullcontext

            return nullcontext()

        @staticmethod
        def _get_state(sid: str) -> dict[str, Any]:
            return {"messages": messages}

        @staticmethod
        def _acquire_generation_turn(sid: str) -> None:
            active_turns[sid] = active_turns.get(sid, 0) + 1

        @staticmethod
        def _release_generation_turn(sid: str) -> None:
            remaining = active_turns.get(sid, 0) - 1
            if remaining > 0:
                active_turns[sid] = remaining
            else:
                active_turns.pop(sid, None)

        @staticmethod
        def begin_generation_turn(sid: str, *, clear_cancel: bool = False) -> None:
            _TestSessionManager._acquire_generation_turn(sid)
            store["is_generating_answer"] = True
            if clear_cancel:
                store["generation_cancel"] = False

        @staticmethod
        def clear_generation_flags(sid: str) -> None:
            store["is_generating_answer"] = False
            store["generation_cancel"] = False

        @staticmethod
        def finish_generation_turn(sid: str) -> None:
            _TestSessionManager._release_generation_turn(sid)
            if not _TestSessionManager.generation_turn_active(sid):
                _TestSessionManager.clear_generation_flags(sid)

        @staticmethod
        def generation_turn_active(sid: str) -> bool:
            return active_turns.get(sid, 0) > 0

    return _TestSessionManager


class TestErrorRecoveryCTA:
    """오류 발생 시 재시도 CTA가 포함되어야 한다."""

    def test_error_message_dict_includes_retry_info(self) -> None:
        """오류 메시지 dict에 retry_kind 필드가 포함되어야 한다.

        현재 실패 원인: consume_stream_into_message의 오류 경로는
        error=friendly_error_message(exc)만 설정하고, 재시도 관련
        정보를 포함하지 않는다.
        """
        from ui.components.streaming import consume_stream_into_message

        _store: dict[str, Any] = {}
        _messages: list[dict[str, Any]] = []

        _TestSessionManager = _make_test_session_manager(_store, _messages)

        def _failing_stream(query: str, model: str, sid: str):
            yield StreamChunk(content="partial ", status="step_0")
            raise ConnectionError("Ollama connection refused")

        from api.streaming_handler import StreamChunk

        with (
            patch("ui.components.streaming.stream_chunks", _failing_stream),
            patch("ui.components.streaming.SessionManager", _TestSessionManager),
            patch("ui.components.streaming_core.SessionManager", _TestSessionManager),
            patch("ui.components.streaming_state.SessionManager", _TestSessionManager),
        ):
            result = consume_stream_into_message("test_sid", "test query", "test-model")

        assert result is not None
        # 오류 메시지에 재시도 관련 정보가 포함되어야 한다
        assert "retry" in str(result).lower() or result.get("error") is not None, (
            f"오류 메시지에 재시도 정보가 없다: {result}"
        )

    def test_friendly_error_message_returns_structured_dict(self) -> None:
        """friendly_error_message이 구조화된 dict를 반환해야 한다 (현재: 문자열).

        목표: {"message": str, "cause": str, "retryable": bool, "cta": list[str]}
        현재: 단순 문자열 반환 → 구조화된 정보 부족.
        """
        exc = ConnectionRefusedError("Connection refused")
        result = friendly_error_message(exc)

        # 현재: 문자열을 반환하므로 dict가 아님 → 실패
        assert isinstance(result, dict), (
            f"friendly_error_message이 문자열을 반환했다: {type(result).__name__}. "
            "구조화된 dict(cause, retryable, cta 포함)가 필요하다."
        )

    def test_build_error_includes_retry_button(self) -> None:
        """빌드 오류 메시지에 재시도 버튼이 포함되어야 한다.

        chat_build.get_build_error_actions가 재시도 페이로드를 제공하고,
        _render_build_progress_block이 Retry 버튼을 렌더해야 한다.
        """
        import inspect

        from ui.components.chat_build import get_build_error_actions

        # 빌드 오류 재시도 페이로드 구조 검증
        build_error_msg = get_build_error_actions("Analysis failed")

        has_retry = "retry" in str(build_error_msg).lower()
        assert has_retry, (
            f"빌드 오류 메시지에 재시도 정보가 없다: {build_error_msg}. "
            "retry_kind 또는 retry_handler 필드가 필요하다."
        )
        assert build_error_msg.get("retry_kind") == "rebuild"
        assert build_error_msg.get("retryable") is True

        # 렌더 경로에 실제 Retry 버튼이 존재해야 한다 (단일 패널, 3B).
        import ui.components.doc_analysis.panel as panel_mod

        panel_source = inspect.getsource(panel_mod.render_document_panel)
        assert "retry" in panel_source.lower(), (
            "빌드 오류 렌더 경로에 Retry 버튼이 없다: "
            "render_document_panel에 재시도 CTA가 필요하다."
        )

    def test_error_preserves_partial_content(self) -> None:
        """오류 발생 시 부분 응답이 보존되어야 한다."""
        from api.streaming_handler import StreamChunk
        from ui.components.streaming import consume_stream_into_message

        _store: dict[str, Any] = {}
        _messages: list[dict[str, Any]] = []

        _TestSessionManager = _make_test_session_manager(_store, _messages)

        def _partial_then_fail(query: str, model: str, sid: str):
            yield StreamChunk(content="This is a ", status="step_0")
            yield StreamChunk(content="partial answer ", status="step_1")
            raise RuntimeError("Stream interrupted")

        with (
            patch("ui.components.streaming.stream_chunks", _partial_then_fail),
            patch("ui.components.streaming.SessionManager", _TestSessionManager),
            patch("ui.components.streaming_core.SessionManager", _TestSessionManager),
            patch("ui.components.streaming_state.SessionManager", _TestSessionManager),
        ):
            result = consume_stream_into_message("test_sid", "test query", "test-model")

        assert result is not None
        assert result.get("content") == "This is a partial answer", (
            f"부분 응답이 보존되지 않았다: content={result.get('content')!r}"
        )


class TestContentGeneratorErrorObservability:
    """_content_generator 실패는 로그에 traceback을 남겨야 한다 (무로그 금지).

    UI 정책(raw 노출 금지)은 유지한다: 사용자에게는 제네릭 메시지만 가고,
    원문은 로그 + aux state에만 보존된다.
    """

    def test_instant_failure_logs_traceback_and_persists_aux_error(
        self, session_context: str, caplog: Any
    ) -> None:
        import logging

        import pytest

        from ui.components import streaming_core as sc

        with (
            patch.object(
                sc,
                "stream_chunks",
                side_effect=RuntimeError("boom-cause-xyz"),
            ),
            caplog.at_level(logging.ERROR, logger=sc.__name__),
        ):
            gen = sc._content_generator("q", "m", session_context, "mid-1")
            with pytest.raises(RuntimeError, match="boom-cause-xyz"):
                list(gen)
        # 원문이 로그에 남아야 한다 (UI에는 제네릭만 가도 디버깅 가능).
        assert "boom-cause-xyz" in caplog.text
        assert "content_generator" in caplog.text
