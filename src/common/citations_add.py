"""``citations_add`` wire-payload normalization — single source.

A ``citations_add`` batch (``items`` / ``base_index`` / ``arr_len`` /
``attempt``) crosses three boundaries: the graph producer
(``core.graph._generate._dispatch_citation_add``), the API wire
(``api.stream_pipeline.chunk_to_stream_events`` → SSE), and the UI
consumer (``ui.components.streaming_core.merge_citations_add``). Every
malformed-field round so far (negative ``base_index``, non-list
``items``, bool ``arr_len``, ``arr_len`` too small to hold its own items)
was fixed only in the UI consumer, while the wire kept forwarding raw
producer fields to external SSE clients — each round re-derived the same
"what counts as malformed" decision in a new place.

This module owns that decision once; ``parse_citations_add_batch`` is
shared by the wire normalizer and the UI ``merge_citations_add`` so the
"what counts as malformed" decision has one implementation instead of two
mirrored copies that drift. Producers normalize before emitting and the
wire normalizes before forwarding, so a batch that reaches any consumer is
contract-valid by construction; the UI merge keeps its shared-parse guard
as a second wall for legacy/cached chunks that bypass the wire. A malformed
batch normalizes to ``None`` — emit/forward nothing — which is the
consumer's drop-the-batch outcome (existing citations stay intact).
"""

from __future__ import annotations

from typing import Any


def _parse_integral_int(value: object) -> int | None:
    """Parse an int or integral float; reject bool/other types."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def parse_citations_add_batch(
    items: object, base_index: object, arr_len: object
) -> tuple[list[Any], int, int] | None:
    """Validate one citations_add batch field set (single decision owner).

    Returns ``(raw_items, base, arr_len)`` preserving item positions (non-dict
    entries stay in their slots; callers skip them at write time), or ``None``
    when the batch is malformed. Shared by ``normalize_citations_add`` and the
    UI ``merge_citations_add`` so both boundaries agree by construction.
    """
    if not isinstance(items, (list, tuple)):
        return None
    raw_items = list(items)
    base = _parse_integral_int(base_index)
    if base is None or base < 0:
        return None
    parsed_arr_len = _parse_integral_int(arr_len)
    if parsed_arr_len is None or parsed_arr_len < base + len(raw_items):
        return None
    return raw_items, base, parsed_arr_len


def normalize_citations_add(payload: object) -> dict[str, Any] | None:
    """Return a contract-valid ``citations_add`` payload, or ``None``.

    Malformed means: payload is not a dict; ``items`` is not a list/tuple;
    ``base_index`` is a bool, non-integral float, or non-number; or
    ``arr_len`` is missing, a bool, a non-integral float or other non-int,
    or smaller than ``base_index + len(items)`` (the producer invariant).
    A missing ``arr_len`` must never default to ``0``: that would turn an
    omission into an authoritative shrink-to-zero at the consumer. Items
    stay positional (non-dict entries become {} placeholders on the wire so
    later items keep their slots), integral-float ``base_index``/``arr_len``
    coerce to int in the shared parser, and a non-int or negative
    ``attempt`` degrades to ``0``.
    """
    if not isinstance(payload, dict):
        return None
    parsed = parse_citations_add_batch(
        payload.get("items"),
        payload.get("base_index", 0),
        payload.get("arr_len"),
    )
    if parsed is None:
        return None
    items_raw, base, arr_len = parsed
    # Keep items positionally intact (round-12 pin): non-dict entries
    # become {} placeholders so later items keep their slots at the
    # consumer merge instead of shifting into wrong positions.
    items = [item if isinstance(item, dict) else {} for item in items_raw]
    attempt_raw = payload.get("attempt", 0)
    attempt = (
        attempt_raw
        if isinstance(attempt_raw, int)
        and not isinstance(attempt_raw, bool)
        and attempt_raw >= 0
        else 0
    )
    return {
        "items": items,
        "base_index": base,
        "arr_len": arr_len,
        "attempt": attempt,
    }
