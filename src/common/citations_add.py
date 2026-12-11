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

This module owns that decision once, mirroring ``merge_citations_add``'s
malformed-batch rules exactly. Producers normalize before emitting and
the wire normalizes before forwarding, so a batch that reaches any
consumer is contract-valid by construction; the UI merge keeps its guard
as a second wall for legacy/cached chunks that bypass the wire. A
malformed batch normalizes to ``None`` — emit/forward nothing — which is
the consumer's drop-the-batch outcome (existing citations stay intact).
"""

from __future__ import annotations

from typing import Any


def normalize_citations_add(payload: object) -> dict[str, Any] | None:
    """Return a contract-valid ``citations_add`` payload, or ``None``.

    Malformed means: payload is not a dict; ``items`` is not a list/tuple;
    ``base_index`` is a bool, non-integral float, or non-number; or
    ``arr_len`` is missing, a bool, a non-integral float or other non-int,
    or smaller than ``base_index + len(items)`` (the producer invariant).
    A missing ``arr_len`` must never default to ``0``: that would turn an
    omission into an authoritative shrink-to-zero at the consumer. Items
    stay positional (non-dict entries are skipped by consumers without
    renumbering), integral-float ``base_index``/``arr_len`` coerce to
    int, and a non-int or negative ``attempt`` degrades to ``0`` — mirroring
    the consumer merge.
    """
    if not isinstance(payload, dict):
        return None
    items_raw = payload.get("items")
    if not isinstance(items_raw, (list, tuple)):
        return None
    # Keep items positionally intact (round-12 pin): non-dict entries
    # become {} placeholders so later items keep their slots at the
    # consumer merge instead of shifting into wrong positions.
    items = [item if isinstance(item, dict) else {} for item in items_raw]

    base_raw = payload.get("base_index", 0)
    if isinstance(base_raw, bool):
        return None
    if isinstance(base_raw, float):
        if not base_raw.is_integer():
            return None
        base = int(base_raw)
    elif isinstance(base_raw, int):
        base = base_raw
    else:
        return None
    if base < 0:
        return None

    arr_len_raw = payload.get("arr_len")
    if isinstance(arr_len_raw, bool):
        return None
    if isinstance(arr_len_raw, float):
        if not arr_len_raw.is_integer():
            return None
        arr_len = int(arr_len_raw)
    elif isinstance(arr_len_raw, int):
        arr_len = arr_len_raw
    else:
        return None
    if arr_len < base + len(items):
        return None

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
