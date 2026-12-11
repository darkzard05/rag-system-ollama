"""API 스트리밍 파이프라인 — 단일 진실 소스 (Single Source of Truth).

Phase 2C: ``stream_buffers`` / ``stream_events`` / ``stream_state_machine`` /
``streaming_handler`` 4개 모듈을 하나로 통합한 파이프라인. ``sse_helpers`` 는
SSE 직렬화 전담으로 유지된다 (5→2).

- SSE 이벤트명 / error-fallback / cancel·dedup 동작은 byte-identical 유지.
- 라우트(path/method/status)·auth 변경 없음.
- 구경로 ``streaming_handler`` 는 순수 re-export shim 으로 유지된다.
- 취소/슬롯 게이팅은 ``common.stream_worker`` 파사드(Task1)를 통해서만
  수행한다 (본 모듈이 API 측 진입점).
"""

from __future__ import annotations

import logging
import sys
import time
from collections.abc import AsyncIterator, Callable, Coroutine
from dataclasses import dataclass
from typing import Any, cast

import orjson

from api.adaptive_controller import (
    AdaptiveStreamingController,
    get_adaptive_controller,
)
from api.sse_helpers import (
    ServerSentEventsHandler,
    StreamingResponseBuilder,
)
from common.citations_add import normalize_citations_add
from common.config import (
    UI_CONTENT_BUFFER_SIZE,
    UI_STREAMING_CONTENT_TIMEOUT_MS,
    UI_STREAMING_THOUGHT_BUFFER_SIZE,
    UI_STREAMING_THOUGHT_TIMEOUT_MS,
)
from common.stream_worker import (
    acquire_stream_slot,
    active_stream_count,
    cancel_stream,
    register_stream,
    release_stream_slot,
    unregister_stream,
    waiting_stream_count,
)
from services.monitoring.performance_monitor import (
    OperationType,
    get_performance_monitor,
)

logger = logging.getLogger(__name__)

# Contract: streaming_handler shim 의 재수출 이름, 이벤트 계약,
# 워커 파사드(TASK1) 진입점을 모두 본 모듈에서 제공한다.
__all__ = ["AdaptiveStreamingController", "PriorityStreamBuffer", "STREAM_EVENT_TYPES", "ServerSentEventsHandler", "StreamChunk", "StreamEvent", "StreamingMetrics", "StreamingResponseBuilder", "StreamingResponseHandler", "TokenStreamBuffer", "acquire_stream_slot", "active_stream_count", "cancel_stream", "chunk_to_stream_events", "get_adaptive_controller", "get_streaming_handler", "register_stream", "release_stream_slot", "unregister_stream", "waiting_stream_count"]  # fmt: skip


# ---------------------------------------------------------------------------
# Chunk / metrics (구 streaming_handler.py — verbatim)
# ---------------------------------------------------------------------------


@dataclass
class StreamChunk:
    """스트리밍 청크 정보"""

    content: str = ""
    timestamp: float = 0.0
    token_count: int = 0
    chunk_index: int = 0
    is_final: bool = False
    is_status_update: bool = False  # 상태 업데이트 여부 명시
    status: str | None = None  # 현재 상태 메시지
    node_name: str | None = None  # 노드 이름 추가
    thought: str = ""  # 사고 과정 필드 기본값으로 빈 문자열
    is_thought: bool = False  # 사고 과정 청크 여부 (우선순위 버퍼용)
    metadata: dict[str, Any] | None = None  # 메타데이터 추가
    performance: dict[str, Any] | None = None  # 통합 성능 통계 추가
    raw_json: bool = False  # 구조화 모드 원시 JSON 스트리밍 플래그
    citations: list[dict[str, Any]] | None = None  # P3: 구조화 인용 배열
    citations_add: dict[str, Any] | None = None  # Phase 1: 증분 인용 페이로드
    # 재생성 패스에서 확정된 최종 본문. True이면 누적분을 대체해야 한다.
    is_replace: bool = False


@dataclass
class StreamingMetrics:
    """스트리밍 성능 메트릭"""

    total_tokens: int = 0
    total_time: float = 0.0
    tokens_per_second: float = 0.0
    chunk_count: int = 0
    first_token_latency: float = 0.0
    avg_chunk_size: float = 0.0
    min_latency: float = float("inf")
    max_latency: float = 0.0


def _estimate_tokens(text: str) -> int:
    """토큰 수 추정 — 한국어/영어 혼용 고려 간이 계산 (char//2)."""
    return max(1, len(text) // 2)


def _coerce_stream_text(value: Any) -> str:
    """Producer-side text coercion (round-14 pin).

    ``chunk_to_stream_events`` already coerces non-str scalars on the wire;
    the producing handler must do the same before concatenating/buffering
    so a malformed scalar (int reasoning/content) cannot kill the stream.
    """
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return str(value)


# ---------------------------------------------------------------------------
# Buffers (구 stream_buffers.py — verbatim)
# ---------------------------------------------------------------------------


class TokenStreamBuffer:
    """
    토큰 버퍼 - 효율적인 버퍼링 및 배치 처리
    """

    def __init__(self, buffer_size: int = 10, timeout_ms: float = 100.0):
        self.buffer_size = buffer_size
        self.timeout_ms = timeout_ms
        self.buffer: list[str] = []
        self.last_flush_time: float = time.time()
        self.token_count = 0  # [추가] 처리된 누적 토큰 수 추적
        self.is_first_token: bool = True

    def add_token(self, token: str) -> str | None:
        self.buffer.append(token)
        self.token_count += 1
        current_time = time.time()

        # [최적화] 첫 토큰은 버퍼링 없이 즉시 전송 (TTFT 우선)
        if self.is_first_token:
            self.is_first_token = False
            return self.flush()

        if (len(self.buffer) >= self.buffer_size) or (
            (current_time - self.last_flush_time) * 1000 >= self.timeout_ms
        ):
            return self.flush()

        return None

    def flush(self) -> str | None:
        if not self.buffer:
            return None

        content = "".join(self.buffer)
        self.buffer.clear()
        self.last_flush_time = time.time()
        return content

    def reset(self) -> None:
        self.buffer.clear()
        self.last_flush_time = time.time()
        self.is_first_token = True
        self.token_count = 0


class PriorityStreamBuffer:
    """
    우선순위 기반 이중 버퍼 - Content(고우선) vs Thought(저우선) 분리
    Phase 2.2: thought가 content 블로킹하지 않도록 분리
    """

    def __init__(
        self,
        content_buffer_size: int = 1,
        content_timeout_ms: float = 10.0,
        thought_buffer_size: int = 5,
        thought_timeout_ms: float = 100.0,
    ):
        # Content 버퍼: 즉시 플러시 지향 — 크기는 호출자가 config(UI_CONTENT_BUFFER_SIZE)로 지정 (기본 1 = 토큰마다 즉시).
        self.content_buffer = TokenStreamBuffer(content_buffer_size, content_timeout_ms)
        # Thought 버퍼: 배치 처리 (size=5, timeout=100ms)
        self.thought_buffer = TokenStreamBuffer(thought_buffer_size, thought_timeout_ms)

    # 호환성 속성 (adaptive controller용)
    @property
    def buffer_size(self) -> int:
        return self.content_buffer.buffer_size

    @buffer_size.setter
    def buffer_size(self, value: int) -> None:
        self.content_buffer.buffer_size = value

    def add_token(self, token: str) -> str | None:
        """호환용: content 버퍼에 추가"""
        return self.content_buffer.add_token(token)

    def add_content(self, token: str) -> str | None:
        """Content 토큰 추가 - 즉시 반환"""
        return self.content_buffer.add_token(token)

    def add_thought(self, token: str) -> str | None:
        """Thought 토큰 추가 - 배치 반환"""
        return self.thought_buffer.add_token(token)

    def flush(self) -> str | None:
        """호환용: content 버퍼 플러시"""
        return self.content_buffer.flush()

    def flush_content(self) -> str | None:
        return self.content_buffer.flush()

    def flush_thought(self) -> str | None:
        return self.thought_buffer.flush()

    def flush_all(self) -> tuple[str | None, str | None]:
        """두 버퍼 모두 플러시"""
        return self.flush_content(), self.flush_thought()

    def reset(self) -> None:
        self.content_buffer.reset()
        self.thought_buffer.reset()


# ---------------------------------------------------------------------------
# Response handler (구 streaming_handler.py — verbatim)
# ---------------------------------------------------------------------------


class StreamingResponseHandler:
    """
    스트리밍 응답 처리기 - 실시간 토큰 스트리밍
    Phase 2.2: PriorityStreamBuffer로 thought/content 분리 버퍼링
    """

    def __init__(
        self,
        content_buffer_size: int = UI_CONTENT_BUFFER_SIZE,
        content_timeout_ms: float = UI_STREAMING_CONTENT_TIMEOUT_MS,
        thought_buffer_size: int = UI_STREAMING_THOUGHT_BUFFER_SIZE,
        thought_timeout_ms: float = UI_STREAMING_THOUGHT_TIMEOUT_MS,
    ):
        self.buffer = PriorityStreamBuffer(
            content_buffer_size,
            content_timeout_ms,
            thought_buffer_size,
            thought_timeout_ms,
        )
        self.metrics = StreamingMetrics()
        self.chunk_index = 0
        self.start_time: float | None = None
        self.first_token_time: float | None = None
        self.last_chunk_time: float | None = None
        self.node_metadata: dict[str, Any] = {}
        self._last_chunk_raw_json: bool = False
        self._last_content_ts: float | None = None
        self._prev_content_ts: float | None = None
        self._max_content_gap: float = 0.0

    def _note_content_ts(self, now: float) -> None:
        """Record a content chunk's timestamp and the max gap between them."""
        self._last_content_ts = now
        if self._prev_content_ts is not None:
            self._max_content_gap = max(
                self._max_content_gap,
                now - self._prev_content_ts,
            )
        self._prev_content_ts = now

    def _note_adaptive_latency(self, now: float, controller: Any) -> None:
        """Record inter-chunk latency and adapt the buffer size."""
        if controller and self.last_chunk_time:
            latency_ms = (now - self.last_chunk_time) * 1000
            controller.record_latency(latency_ms)
            self.buffer.buffer_size = controller.get_buffer_size()
        self.last_chunk_time = now

    async def stream_graph_events(
        self,
        event_stream: AsyncIterator[tuple[str, Any]],
        adaptive_controller: Any = None,
        *,
        _remaining: list[StreamChunk] | None = None,
    ) -> AsyncIterator[StreamChunk]:
        """
        astream(stream_mode=["messages", "custom"])의 이벤트를 소비하여
        가공된 스트리밍 청크를 생성합니다.
        """
        from contextlib import aclosing

        self.start_time = time.time()
        self.last_chunk_time = self.start_time
        self.chunk_index = 0
        self.metrics = StreamingMetrics()
        self.first_token_time = None
        self.buffer.reset()
        self.node_metadata = {}
        self._last_chunk_raw_json = False
        self._last_content_ts = None
        self._prev_content_ts = None
        self._max_content_gap = 0.0
        # Adaptive controller와의 호환성을 위해 버퍼 크기 속성 제공
        self.buffer_size = self.buffer.content_buffer.buffer_size

        try:
            async with aclosing(cast(Any, event_stream)) as stream:
                async for mode, data in stream:
                    current_time = time.time()

                    if mode == "custom":
                        if not isinstance(data, dict):
                            continue
                        status = data.get("status")
                        if status:
                            yield StreamChunk(
                                content="",
                                timestamp=current_time,
                                token_count=0,
                                chunk_index=self.chunk_index,
                                is_status_update=True,
                                status=_coerce_stream_text(status),
                            )
                            self.chunk_index += 1

                        if "documents" in data:
                            yield StreamChunk(
                                content="",
                                timestamp=current_time,
                                token_count=0,
                                chunk_index=self.chunk_index,
                                metadata={"documents": data["documents"]},
                            )
                            self.chunk_index += 1

                        # [최적화] custom 이벤트의 content와 thought도 PriorityStreamBuffer를 통해 버퍼링
                        content = _coerce_stream_text(data.get("content"))
                        thought = _coerce_stream_text(data.get("thought"))
                        raw_json = bool(data.get("raw_json", False))

                        if thought:
                            buffered_thought = self.buffer.add_thought(thought)
                            if buffered_thought:
                                yield StreamChunk(
                                    content="",
                                    timestamp=current_time,
                                    token_count=0,
                                    chunk_index=self.chunk_index,
                                    thought=buffered_thought,
                                    is_thought=True,
                                    raw_json=raw_json,
                                )
                                self.chunk_index += 1

                        if content:
                            if self.first_token_time is None:
                                self.first_token_time = current_time
                            self._last_chunk_raw_json = bool(raw_json)
                            self._note_content_ts(current_time)

                            # 레이턴시 측정 및 버퍼 크기 적응형 조정
                            self._note_adaptive_latency(
                                current_time, adaptive_controller
                            )

                            # PriorityStreamBuffer에 누적 후 배치 단위 방출
                            buffered_content = self.buffer.add_content(content)
                            if buffered_content:
                                chunk = StreamChunk(
                                    content=buffered_content,
                                    timestamp=current_time,
                                    token_count=_estimate_tokens(buffered_content),
                                    chunk_index=self.chunk_index,
                                    raw_json=raw_json,
                                )
                                self.metrics.total_tokens += chunk.token_count
                                self.metrics.chunk_count += 1
                                yield chunk
                                self.chunk_index += 1

                        # P3: 구조화된 인용 배열(citations[])을 청크로 전달한다.
                        if "citations" in data:
                            cits = data["citations"]
                            if isinstance(cits, list):
                                yield StreamChunk(
                                    content="",
                                    timestamp=current_time,
                                    chunk_index=self.chunk_index,
                                    citations=cits,
                                )
                                self.chunk_index += 1

                        # Phase 1: 증분 인용 이벤트 (items/base_index/arr_len/attempt)
                        if "items" in data and "base_index" in data:
                            yield StreamChunk(
                                content="",
                                timestamp=current_time,
                                chunk_index=self.chunk_index,
                                citations_add=data,
                            )
                            self.chunk_index += 1

                    elif mode == "messages":
                        from langchain_core.messages import AIMessageChunk

                        chunk_obj, _ = data if isinstance(data, tuple) else (data, {})

                        if isinstance(chunk_obj, AIMessageChunk) or hasattr(
                            chunk_obj, "content"
                        ):
                            content = getattr(chunk_obj, "content", "")
                            thought = ""

                            if (
                                hasattr(chunk_obj, "content_blocks")
                                and chunk_obj.content_blocks
                            ):
                                for block in chunk_obj.content_blocks:
                                    if (
                                        isinstance(block, dict)
                                        and block.get("type") == "reasoning"
                                    ):
                                        thought += _coerce_stream_text(
                                            block.get("reasoning", "")
                                        )

                            additional_kwargs = getattr(
                                chunk_obj, "additional_kwargs", {}
                            )
                            if not thought and additional_kwargs:
                                thought = _coerce_stream_text(
                                    additional_kwargs.get("reasoning_content")
                                    or additional_kwargs.get("reasoning")
                                    or additional_kwargs.get("thinking")
                                    or additional_kwargs.get("thought")
                                    or ""
                                )

                            if isinstance(content, list):
                                actual_content = ""
                                for item in content:
                                    if isinstance(item, dict):
                                        if item.get("type") == "text":
                                            actual_content += _coerce_stream_text(
                                                item.get("text", "")
                                            )
                                        elif item.get("type") == "reasoning":
                                            thought += _coerce_stream_text(
                                                item.get("reasoning", "")
                                            )
                                    elif isinstance(item, str):
                                        actual_content += item
                                content = actual_content
                            else:
                                content = _coerce_stream_text(content)

                            self._note_adaptive_latency(
                                current_time, adaptive_controller
                            )

                            if thought:
                                yield StreamChunk(
                                    content="",
                                    timestamp=current_time,
                                    token_count=0,
                                    chunk_index=self.chunk_index,
                                    thought=thought,
                                    is_thought=True,
                                )
                                self.chunk_index += 1

                            if content:
                                if self.first_token_time is None:
                                    self.first_token_time = current_time
                                self._last_chunk_raw_json = False
                                self._note_content_ts(current_time)

                                # Phase 2.2: content는 즉시 플러시되는 content 버퍼에 추가
                                buffered_content = self.buffer.add_content(content)
                                if buffered_content:
                                    chunk = StreamChunk(
                                        content=buffered_content,
                                        timestamp=current_time,
                                        token_count=_estimate_tokens(buffered_content),
                                        chunk_index=self.chunk_index,
                                    )
                                    self.metrics.total_tokens += chunk.token_count
                                    self.metrics.chunk_count += 1
                                    yield chunk
                                    self.chunk_index += 1

                    elif mode == "updates":
                        for node_name, node_output in (
                            data.items() if isinstance(data, dict) else []
                        ):
                            if not isinstance(node_output, dict):
                                continue
                            if node_name == "retrieve":
                                docs = node_output.get("relevant_docs", [])
                                if docs:
                                    yield StreamChunk(
                                        content="",
                                        timestamp=current_time,
                                        token_count=0,
                                        chunk_index=self.chunk_index,
                                        metadata={"documents": docs},
                                        status=f"관련 문서 {len(docs)}개를 찾았습니다.",
                                    )
                                    self.chunk_index += 1
                            elif node_name == "generate":
                                perf = node_output.get("performance")
                                if perf:
                                    self.node_metadata.update(perf)
                                    # or-패턴: total_tokens==0일 때만 perf 값으로 대체
                                    self.metrics.total_tokens = (
                                        self.metrics.total_tokens
                                        or perf.get("token_count", 0)
                                    )
                                    input_tokens = perf.get("input_token_count", 0)

                                    yield StreamChunk(
                                        content="",
                                        timestamp=current_time,
                                        chunk_index=self.chunk_index,
                                        performance={
                                            **perf,
                                            "total_time": self.metrics.total_time,
                                            "ttft": self.metrics.first_token_latency,
                                            "tps": self.metrics.tokens_per_second,
                                            "input_token_count": input_tokens,
                                        },
                                    )
                                    self.chunk_index += 1

                    elif mode == "replace":
                        # 재생성 패스의 확정 본문: 직전 패스의 미플러시 잔여분은
                        # 폐기하고 최종 답변으로 교체한다 (중복 누적 방지).
                        self.buffer.flush_all()
                        replace_content = str(data.get("content") or "")
                        replace_citations = data.get("citations")
                        if replace_content:
                            yield StreamChunk(
                                content=replace_content,
                                timestamp=current_time,
                                token_count=_estimate_tokens(replace_content),
                                chunk_index=self.chunk_index,
                                is_replace=True,
                                is_final=True,
                                citations=replace_citations
                                if isinstance(replace_citations, list)
                                else None,
                            )
                            self.chunk_index += 1

        except (RuntimeError, ValueError, TypeError) as e:
            logger.error(f"[Streaming] 스트림 처리 중 오류: {e}", exc_info=True)
            raise
        finally:
            exc_type, _, _ = sys.exc_info()
            # A propagating exception (including GeneratorExit/CancelledError)
            # must not be suspended by a yield here: a consumer that stops at
            # these tail chunks would discard the error and report success.
            is_exit = exc_type is not None

            # Phase 2.2: 두 버퍼 모두 플러시
            _t_tail = time.perf_counter()
            remaining_content, remaining_thought = self.buffer.flush_all()

            final_chunk: StreamChunk | None = None
            if remaining_content:
                final_chunk = StreamChunk(
                    content=remaining_content,
                    timestamp=time.time(),
                    token_count=_estimate_tokens(remaining_content),
                    chunk_index=self.chunk_index,
                    is_final=True,
                    raw_json=self._last_chunk_raw_json,
                )
                self.metrics.total_tokens += final_chunk.token_count
                self.metrics.chunk_count += 1

            thought_chunk: StreamChunk | None = None
            if remaining_thought:
                thought_chunk = StreamChunk(
                    content="",
                    timestamp=time.time(),
                    token_count=0,
                    chunk_index=self.chunk_index,
                    thought=remaining_thought,
                    is_thought=True,
                )
                self.chunk_index += 1

            if _remaining is not None:
                if final_chunk is not None:
                    _remaining.append(final_chunk)
                if thought_chunk is not None:
                    _remaining.append(thought_chunk)
            else:
                if not is_exit:
                    if final_chunk is not None:
                        yield final_chunk
                    if thought_chunk is not None:
                        yield thought_chunk

            self.metrics.total_time = time.time() - (self.start_time or time.time())
            if self.first_token_time and self.start_time:
                self.metrics.first_token_latency = (
                    self.first_token_time - self.start_time
                )
            if self.metrics.total_time > 0:
                self.metrics.tokens_per_second = (
                    self.metrics.total_tokens / self.metrics.total_time
                )

            final_performance = {
                **self.node_metadata,
                "total_time": self.metrics.total_time,
                "ttft": self.metrics.first_token_latency,
                "tps": self.metrics.tokens_per_second,
                "token_count": self.metrics.total_tokens,
            }

            perf_chunk = StreamChunk(
                content="",
                timestamp=time.time(),
                is_final=True,
                performance=final_performance,
            )
            logger.info(
                "[PERF] stream tail flush took %.3fs",
                time.perf_counter() - _t_tail,
            )
            if self._last_content_ts is not None:
                logger.info(
                    "[PERF] stream post-content stall took %.3fs",
                    time.time() - self._last_content_ts,
                )
                logger.info(
                    "[PERF] stream max token gap took %.3fs",
                    self._max_content_gap,
                )
            if _remaining is not None:
                _remaining.append(perf_chunk)
            else:
                if not is_exit:
                    yield perf_chunk

    async def stream_response(
        self,
        response_generator: AsyncIterator[str],
        on_chunk: Callable[[StreamChunk], Coroutine[Any, Any, None]],
        on_complete: Callable[[], Coroutine[Any, Any, None]] | None = None,
        on_error: Callable[[Exception], Coroutine[Any, Any, None]] | None = None,
        adaptive_controller: Any = None,
    ) -> StreamingMetrics:
        self.start_time = time.time()
        self.metrics = StreamingMetrics()
        self.chunk_index = 0

        with get_performance_monitor().track_operation(
            OperationType.LLM_INFERENCE,
            {"stage": "streaming", "buffer_size": self.buffer.buffer_size},
        ) as op:
            try:
                async for token in response_generator:
                    if adaptive_controller:
                        new_size = adaptive_controller.get_buffer_size()
                        if self.buffer.buffer_size != new_size:
                            self.buffer.buffer_size = new_size

                    if self.first_token_time is None:
                        self.first_token_time = time.time()
                        self.metrics.first_token_latency = (
                            self.first_token_time - self.start_time
                        )

                    # Phase 2.2: content 버퍼에 추가 (즉시 플러시)
                    buffered_content = self.buffer.add_content(token)

                    if buffered_content:
                        chunk = StreamChunk(
                            content=buffered_content,
                            timestamp=time.time(),
                            token_count=len(buffered_content.split()),
                            chunk_index=self.chunk_index,
                            is_final=False,
                        )

                        self.metrics.total_tokens += chunk.token_count
                        self.metrics.chunk_count += 1

                        latency = chunk.timestamp - self.start_time
                        self.metrics.min_latency = min(
                            self.metrics.min_latency, latency
                        )
                        self.metrics.max_latency = max(
                            self.metrics.max_latency, latency
                        )

                        await on_chunk(chunk)
                        self.chunk_index += 1

                # Phase 2.2: 두 버퍼 모두 플러시
                remaining_content, remaining_thought = self.buffer.flush_all()
                if remaining_content:
                    final_chunk = StreamChunk(
                        content=remaining_content,
                        timestamp=time.time(),
                        token_count=len(remaining_content.split()),
                        chunk_index=self.chunk_index,
                        is_final=True,
                    )
                    self.metrics.total_tokens += final_chunk.token_count
                    self.metrics.chunk_count += 1
                    await on_chunk(final_chunk)

                self.metrics.total_time = time.time() - self.start_time
                self.metrics.tokens_per_second = (
                    self.metrics.total_tokens / self.metrics.total_time
                    if self.metrics.total_time > 0
                    else 0
                )
                self.metrics.avg_chunk_size = (
                    self.metrics.total_tokens / self.metrics.chunk_count
                    if self.metrics.chunk_count > 0
                    else 0
                )

                if on_complete:
                    await on_complete()

                op.tokens = self.metrics.total_tokens

            except (RuntimeError, ValueError) as e:
                logger.error(f"[Streaming] 에러: {e}")
                op.error = str(e)
                if on_error:
                    await on_error(e)
                else:
                    raise

        return self.metrics


def _current_content_buffer_size() -> int:
    for modname in ("api.streaming_handler", "src.api.streaming_handler"):
        mod = sys.modules.get(modname)
        if mod is not None and "UI_CONTENT_BUFFER_SIZE" in mod.__dict__:
            try:
                return int(mod.__dict__["UI_CONTENT_BUFFER_SIZE"])
            except (TypeError, ValueError):
                break
    return UI_CONTENT_BUFFER_SIZE


def get_streaming_handler() -> StreamingResponseHandler:
    """call-time 상수 읽기 seam: ``UI_CONTENT_BUFFER_SIZE`` 패치가 반영된다."""
    return StreamingResponseHandler(
        content_buffer_size=_current_content_buffer_size(),
        content_timeout_ms=UI_STREAMING_CONTENT_TIMEOUT_MS,
        thought_buffer_size=UI_STREAMING_THOUGHT_BUFFER_SIZE,
        thought_timeout_ms=UI_STREAMING_THOUGHT_TIMEOUT_MS,
    )


# ---------------------------------------------------------------------------
# Events (구 stream_events.py — verbatim)
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Canonical event type registry — keep in sync with StreamEvent type field.
# Contract tests validate this tuple matches the seven mapping branches below.
# ---------------------------------------------------------------------------
STREAM_EVENT_TYPES: tuple[str, ...] = (
    "status",
    "message",
    "thought",
    "sources",
    "citations_add",
    "citations",
    "metrics",
)


@dataclass(frozen=True)
class StreamEvent:
    """불변 스트리밍 이벤트 컨테이너.

    Attributes:
        type: 이벤트 종류 (STREAM_EVENT_TYPES 중 하나).
        payload: 이벤트별 데이터 딕셔너리.
    """

    type: str
    payload: dict[str, Any]


def _json_safe_value(value: Any) -> bool:
    """True when ``value`` survives the WIRE encoder (orjson) without error."""
    try:
        orjson.dumps(value)
        return True
    except (TypeError, ValueError):
        return False


def _json_sanitize(value: Any) -> Any:
    """Replace unserializable leaves with None, preserving structure.

    citations_add items are positional: dropping an item shifts every
    later item into the wrong slot (round-11 pin), so sanitize in place
    instead of filtering.
    """
    if isinstance(value, dict):
        # Non-str keys crash JSON encoders (round-12 pin): drop those
        # entries, keep the rest of the mapping intact.
        return {k: _json_sanitize(v) for k, v in value.items() if isinstance(k, str)}
    if isinstance(value, (list, tuple)):
        return [_json_sanitize(v) for v in value]
    return value if _json_safe_value(value) else None


def chunk_to_stream_events(chunk: StreamChunk) -> list[StreamEvent]:
    """StreamChunk를 순서가 보장된 StreamEvent 목록으로 변환합니다.

    각 필드는 독립적으로 검사되며, 하나의 Chunk에서 여러 이벤트가
    생성될 수 있습니다. 반환 순서는 항상 1→7 (status→metrics)으로 고정됩니다.

    빈 값이나 누락된 필드는 해당 이벤트를 생성하지 않습니다.

    Args:
        chunk: 변환할 스트리밍 청크.

    Returns:
        이벤트 목록 (빈 청크의 경우 빈 리스트).
    """
    events: list[StreamEvent] = []

    # 모든 필드는 getattr로 방어적으로 읽는다: 테스트는 물론,
    # 일부 필드만 가진 duck-typed 청크(SimpleNamespace 등)도
    # AttributeError 없이 처리되어야 한다 (기존 소비자 방어 패턴과 동일).
    status = getattr(chunk, "status", None)
    node_name = getattr(chunk, "node_name", None)
    content = getattr(chunk, "content", None)
    thought = getattr(chunk, "thought", None)
    metadata = getattr(chunk, "metadata", None)
    citations = getattr(chunk, "citations", None)
    citations_add = getattr(chunk, "citations_add", None)
    performance = getattr(chunk, "performance", None)
    is_replace = bool(getattr(chunk, "is_replace", False))

    # Wire type guards (round-7 interrogate pin): non-str status/content/
    # thought payloads crashed UI consumers (thought += 123) or landed on
    # the wire verbatim — coerce scalar payloads to str at this boundary.
    if status:
        events.append(
            StreamEvent(
                "status",
                {
                    "message": _json_sanitize(
                        status if isinstance(status, str) else str(status)
                    ),
                    "node": node_name if isinstance(node_name, str) else None,
                },
            )
        )

    # 2. message — LLM 응답 콘텐츠 (재생성 확정분은 replace 플래그로 구분)
    if content:
        message_payload: dict[str, Any] = {
            "content": _json_sanitize(
                content if isinstance(content, str) else str(content)
            )
        }
        if is_replace:
            message_payload["replace"] = True
        events.append(StreamEvent("message", message_payload))

    # 3. thought — 모델 사고 과정
    if thought:
        events.append(
            StreamEvent(
                "thought",
                {
                    "content": _json_sanitize(
                        thought if isinstance(thought, str) else str(thought)
                    )
                },
            )
        )

    # 4. sources — 원본 문서 (자르기 없이 전달)
    # Non-list payloads are producer defects: None would crash list
    # consumers downstream and a string would fabricate per-character
    # sources (round-6 interrogate pin). Only list/tuple payloads emit.
    if isinstance(metadata, dict) and "documents" in metadata:
        _docs = metadata["documents"]
        if isinstance(_docs, (list, tuple)):
            events.append(StreamEvent("sources", {"documents": list(_docs)}))

    # 5. citations_add — 증분 인용 (items/base_index/arr_len/attempt 보존)
    # The shared normalizer owns the malformed-batch decision (same rules
    # as the UI merge): a defective producer payload drops the event
    # instead of forwarding raw fields to SSE clients or crashing on .get.
    normalized_add = normalize_citations_add(citations_add)
    if normalized_add is not None:
        # Drop unserializable item fields too (round-9 interrogate pin):
        # shape-normalized items with set/object values crash the encoder
        # and take the whole stream down with them.
        normalized_add = {
            **normalized_add,
            "items": [_json_sanitize(it) for it in normalized_add["items"]],
        }
        events.append(StreamEvent("citations_add", normalized_add))

    # 6. citations — 구조화된 인용. 재생성 확정분은 빈 배열도 내려보내어
    #    소비자가 이전 패스의 인용을 지운다 (빈 배열 필터는 오래된 참조 잔류).
    #    Non-list payloads are producer defects: passing a string/dict
    #    through would fabricate items in list(payload) consumers, so a
    #    replace clears with [] and a plain chunk emits no citations event.
    # Drop non-dict citation entries at the wire boundary (round-7 pin):
    # fabricated scalars/strings must not reach SSE clients. Dict item
    # fields stay producer-shaped (enriched citations are typed upstream).
    # Unserializable values would crash the whole SSE stream at encode
    # time (round-8 interrogate pin): drop such items/payloads here.
    # Sanitize dict items in place (round-12 pin): dropping a whole item
    # renumbers the following citations in index-based consumers.
    _citations = (
        [_json_sanitize(c) for c in citations if isinstance(c, dict)]
        if isinstance(citations, list)
        else []
    )
    if is_replace or isinstance(citations, list):
        events.append(StreamEvent("citations", {"citations": _citations}))

    # 7. metrics — 성능 통계 (sanitize leaves in place; one bad leaf must
    # not drop the whole event — round-12 pin)
    if isinstance(performance, dict) and performance:
        events.append(StreamEvent("metrics", {"metrics": _json_sanitize(performance)}))

    return events
