from __future__ import annotations

from unittest.mock import patch

import pytest

from core.session import SessionManager
from ui.components import streaming_core as sc
from ui.components.streaming import friendly_error_message
from ui.strings import t


def test_content_generator_error_not_overwritten_by_finally():
    sid = "test_error_preserve_sid"
    SessionManager.reset_all_state(sid)

    # 스트리밍 도중 예외 발생 유도
    with patch.object(
        sc, "stream_chunks", side_effect=RuntimeError("Ollama connection lost")
    ):
        gen = sc._content_generator("q", "model", sid, "mid_err")
        with pytest.raises(RuntimeError):
            list(gen)

    # finally가 error 키를 지우거나 complete: True로 덮어쓰지 않았는지 검증
    aux = SessionManager.get("stream_active_aux", session_id=sid)
    assert aux is not None
    assert aux.get("error") == "Ollama connection lost", (
        f"Error was swallowed: {aux.get('error')}"
    )
    assert aux.get("complete") is False, "Failure state was marked as complete: True"


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        (
            "스트리밍 응답을 기다리는 동안 시간이 초과되었습니다.",
            "timed out",
        ),
        (
            "동시 스트림 실행 한도를 초과했습니다. 잠시 후 다시 시도해 주세요.",
            "try again",
        ),
        # Hard-ceiling path (streaming_core UI_STREAMING_HARD_TIMEOUT): the
        # wording is "타임아웃이 초과", not "시간이 초과", so it needs its own
        # signature or it collapses to the generic fallback.
        (
            "스트리밍 절대 상한 타임아웃이 초과되었습니다. "
            "네트워크 및 모델 상태를 확인해주세요.",
            "timed out",
        ),
    ],
)
def test_korean_stream_errors_keep_specific_cause(message: str, expected: str) -> None:
    """Korean timeout/limit errors must not collapse to the generic fallback."""
    result = friendly_error_message(RuntimeError(message))
    assert result != t("stream_err_generic")
    assert expected in str(result).lower()
