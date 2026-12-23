"""
SSE 헬퍼 모듈 - SSE 이벤트 직렬화 및 응답 버퍼
Task 12의 streaming_handler.py에서 분리 (PHASE 3-P1)
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import TYPE_CHECKING, Any

import orjson

if TYPE_CHECKING:
    from api.stream_pipeline import StreamChunk

__all__ = [
    "ServerSentEventsHandler",
    "StreamingResponseBuilder",
    "json_safe_value",
    "json_sanitize",
]

# A str leaf fails the orjson wire encoder only when it carries an unpaired
# (lone) surrogate. Each such code point is swapped for U+FFFD so the rest of
# the text survives (interrogate 2026-12-23: nulling the whole leaf dropped
# every good token coalesced with one bad escape).
_LONE_SURROGATE_RE = re.compile(r"[\ud800-\udfff]")


def json_safe_value(value: Any) -> bool:
    """True when ``value`` survives the WIRE encoder (orjson) without error."""
    try:
        orjson.dumps(value)
        return True
    except (TypeError, ValueError, RecursionError):
        return False


def _rescue_str(value: str) -> str | None:
    """Replace lone surrogates with U+FFFD; None if the result is still bad."""
    rescued = _LONE_SURROGATE_RE.sub("\ufffd", value)
    return rescued if json_safe_value(rescued) else None


def json_sanitize(value: Any, _path: frozenset[int] | None = None) -> Any:
    """Replace unserializable leaves, preserving structure.

    Strings failing the WIRE encoder carry lone surrogates; those code points
    become U+FFFD instead of nulling the leaf, so the surrounding good tokens
    stay on the wire. Every other unserializable leaf still becomes None.

    This is the one wire-sanitization pass: ``format_sse_event`` applies it
    to every payload at the encoder choke point, so no producer branch has
    to remember to sanitize its own payload (the per-branch guards drifted
    eight times: ``642ac64``, ``75e69e4``, ``8c7cc0b``, ``d21ca86``,
    ``8d501fb``, ``eb9ce91``, ``825eef1``, ``f27cd1c``). Structure is
    preserved — list items are sanitized in place, never dropped, because
    citations_add items are positional (round-11 pin). Cyclic containers
    sanitize the back-edge to None instead of recursing forever, while a
    shared (non-cyclic) sub-object is kept at every reference.
    """
    if isinstance(value, dict):
        oid = id(value)
        if _path is not None and oid in _path:
            return None
        path = (frozenset() if _path is None else _path) | {oid}
        # Non-str keys crash JSON encoders (round-12 pin): drop those
        # entries, keep the rest of the mapping intact.
        return {
            k: json_sanitize(v, path) for k, v in value.items() if isinstance(k, str)
        }
    if isinstance(value, (list, tuple)):
        oid = id(value)
        if _path is not None and oid in _path:
            return None
        path = (frozenset() if _path is None else _path) | {oid}
        return [json_sanitize(v, path) for v in value]
    if json_safe_value(value):
        return value
    if isinstance(value, str):
        return _rescue_str(value)
    return None


class ServerSentEventsHandler:
    @staticmethod
    def format_sse_event(
        event_type: str | None, data: dict[str, Any], event_id: int | None = None
    ) -> str:
        id_part = f"id: {event_id}\n" if event_id is not None else ""
        event_part = f"event: {event_type}\n" if event_type else ""
        # Sanitize at the encoder choke point: any payload reaching the
        # wire — from chunk_to_stream_events branches, error/end frames,
        # or future producers — is made orjson-safe here, in place.
        safe = json_sanitize(data)
        return f"{id_part}{event_part}data: {orjson.dumps(safe).decode('utf-8')}\n\n"

    @staticmethod
    def format_sse_error(error_message: str, error_code: int = 500) -> str:
        data = {
            "error": error_message,
            "code": error_code,
            "timestamp": datetime.now().isoformat(),
        }
        return ServerSentEventsHandler.format_sse_event("error", data)

    @staticmethod
    def format_sse_keepalive(message: str = "keep-alive") -> str:
        return f": {message}\n\n"

    @staticmethod
    def format_sse_batch(
        events: list[tuple[str | None, dict[str, Any], int | None]],
    ) -> str:
        """
        여러 SSE 이벤트를 배치로 직렬화합니다.
        Phase 2.4: 네트워크 라운드트립 감소용 배치 포장
        """
        if not events:
            return ""

        return "".join(
            ServerSentEventsHandler.format_sse_event(event_type, data, event_id)
            for event_type, data, event_id in events
        )


class StreamingResponseBuilder:
    def __init__(self, max_buffer_size: int = 100000):
        self.chunks: list[StreamChunk] = []
        self.max_buffer_size = max_buffer_size
        self.total_content = ""

    def add_chunk(self, chunk: StreamChunk) -> None:
        if len(self.total_content) + len(chunk.content) > self.max_buffer_size:
            while self.chunks and len(self.total_content) > self.max_buffer_size * 0.8:
                removed = self.chunks.pop(0)
                self.total_content = self.total_content[len(removed.content) :]
        self.chunks.append(chunk)
        self.total_content += chunk.content

    def get_content(self) -> str:
        return self.total_content

    def get_chunks(self) -> list[StreamChunk]:
        return self.chunks

    def reset(self) -> None:
        self.chunks.clear()
        self.total_content = ""
