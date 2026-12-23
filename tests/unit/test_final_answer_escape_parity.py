"""Gate: the final_answer extractor must decode JSON escapes exactly like json.loads.

interrogate finding (2026-12-23): ``common/final_answer.py``'s incremental
scanner (a) lacked ``\\b``/``\\f``/``\\r`` in ``_ESCAPE_DECODE`` and (b) decoded
each ``\\uXXXX`` half of a surrogate pair with ``chr()`` separately, producing
lone surrogates where ``json.loads`` yields the combined character. The
displayed text then diverged from the authoritative parse, and on the SSE wire
orjson raised TypeError on lone surrogates, so ``json_sanitize`` nulled the
WHOLE message batch (``content:null``) — dropping tokens and desyncing the
persisted answer. ``_graph_core._extract_json_string`` (the repair path)
already combines pairs and decodes b/f/r; this gate pins the streaming
extractor to the same semantics, including escapes split across chunk
boundaries.
"""

from __future__ import annotations

import json

import pytest

from api.sse_helpers import ServerSentEventsHandler
from api.stream_pipeline import StreamChunk, chunk_to_stream_events
from common.final_answer import FinalAnswerExtractor

EMOJI_ANSWER = "hello 😀 world"
CONTROL_ANSWER = "a\bb\fc\rd\ne"


def _extract(blob: str, chunk_size: int | None = None) -> str:
    """Feed a raw JSON blob through the extractor; return the joined display text."""
    extractor = FinalAnswerExtractor()
    if chunk_size is None:
        deltas = [extractor.feed(blob)]
    else:
        deltas = [
            extractor.feed(blob[i : i + chunk_size])
            for i in range(0, len(blob), chunk_size)
        ]
    deltas.append(extractor.finalize())
    return "".join(deltas)


def _blob(answer: str) -> str:
    """ensure_ascii=True forces \\uXXXX escapes (surrogate pairs for astral chars)."""
    return json.dumps(
        {"final_answer": answer, "citations": [], "confidence": 0.9},
        ensure_ascii=True,
    )


@pytest.mark.parametrize("chunk_size", [None, 2, 3, 5, 7])
def test_surrogate_pair_matches_json_loads(chunk_size: int | None) -> None:
    """A surrogate-pair escape must yield the combined character, not two lone halves."""
    blob = _blob(EMOJI_ANSWER)
    assert "\\ud83d\\ude00" in blob  # sanity: the blob really carries the pair

    displayed = _extract(blob, chunk_size)

    assert displayed == EMOJI_ANSWER
    assert displayed == json.loads(blob)["final_answer"]


@pytest.mark.parametrize("chunk_size", [None, 3, 5])
def test_control_escapes_match_json_loads(chunk_size: int | None) -> None:
    """\\b, \\f, \\r must decode to control characters like json.loads does."""
    blob = _blob(CONTROL_ANSWER)
    assert "\\b" in blob and "\\f" in blob and "\\r" in blob

    displayed = _extract(blob, chunk_size)

    assert displayed == CONTROL_ANSWER
    assert displayed == json.loads(blob)["final_answer"]


def test_lone_surrogate_stays_lone_like_json_loads() -> None:
    """An unpairable high surrogate is kept lone (json.loads parity, no crash)."""
    blob = '{"final_answer": "a\\ud83db", "citations": []}'
    truth = json.loads(blob)["final_answer"]
    assert truth == "a\ud83db"

    assert _extract(blob) == truth


def test_sse_wire_keeps_combined_emoji_content() -> None:
    """The extractor output for a pair escape must survive the wire un-nulled."""
    displayed = _extract(_blob(EMOJI_ANSWER))
    assert displayed == EMOJI_ANSWER  # precondition: no lone surrogates left

    events = chunk_to_stream_events(StreamChunk(content=displayed, raw_json=False))
    msg = [e for e in events if e.type == "message"]
    assert msg, "expected a message event"

    frame = ServerSentEventsHandler.format_sse_event("message", msg[0].payload, 0)
    data_line = next(ln for ln in frame.splitlines() if ln.startswith("data: "))
    payload = json.loads(data_line.removeprefix("data: "))

    assert payload["content"] == displayed, (
        f"wire content corrupted: {payload['content']!r}"
    )


def test_lone_surrogate_survives_wire_with_replacement_char() -> None:
    """A genuinely unpaired surrogate must not null the whole coalesced batch.

    orjson rejects lone surrogates; the wire sanitizer swaps them for U+FFFD
    so the good tokens around a bad escape stay on the wire instead of the
    entire content leaf becoming None.
    """
    poisoned = "OK tokens before\ud83d\ude00and after"
    events = chunk_to_stream_events(StreamChunk(content=poisoned, raw_json=False))
    msg = [e for e in events if e.type == "message"]
    assert msg, "expected a message event"

    frame = ServerSentEventsHandler.format_sse_event("message", msg[0].payload, 0)
    data_line = next(ln for ln in frame.splitlines() if ln.startswith("data: "))
    payload = json.loads(data_line.removeprefix("data: "))

    content = payload["content"]
    assert isinstance(content, str), f"wire content nulled: {payload!r}"
    assert content.startswith("OK tokens before")
    assert content.endswith("and after")
    assert "\ufffd" in content
