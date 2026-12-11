"""``citations_add`` batches are normalized at producer and wire, once.

Every malformed-field round (``c122e67`` negative ``base_index``,
``549307d`` pinned, ``12c0d43`` malformed batches / empty replace,
``4c16308`` non-list ``items``, ``b5204f3`` malformed base) hardened only
the UI consumer (``merge_citations_add``) while
``api.stream_pipeline.chunk_to_stream_events`` kept forwarding raw
producer fields — ``citations_add.get("base_index", 0)`` and friends —
to external SSE clients. The "what counts as malformed" decision was
re-derived per boundary.

``common.citations_add.normalize_citations_add`` now owns that decision
(mirroring the merge's malformed-batch rules). The graph producer and
the API wire both normalize before emitting/forwarding; the UI merge
keeps its guard as a second wall for legacy chunks. This gate rejects a
``citations_add`` construction site that does not normalize in the same
function, and pins the normalizer's malformed corpus.
"""

from __future__ import annotations

import ast
import pathlib
from types import SimpleNamespace
from typing import Any

import pytest

from api.stream_pipeline import chunk_to_stream_events
from common.citations_add import normalize_citations_add

_SRC_ROOT = pathlib.Path(__file__).resolve().parents[2] / "src"


def _is_citations_add_construction(node: ast.Call) -> bool:
    """True for ``StreamEvent("citations_add", ...)`` / ``_dispatch_event(...)``."""
    if not node.args:
        return False
    first = node.args[0]
    return (
        isinstance(first, ast.Constant)
        and first.value == "citations_add"
        and isinstance(node.func, ast.Name)
        and node.func.id in {"StreamEvent", "_dispatch_event"}
    )


def _unnormalized_constructions(source: str) -> list[str]:
    """Functions that build/send a citations_add event without normalizing."""
    tree = ast.parse(source)
    problems: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        builds_event = False
        normalizes = False
        for sub in ast.walk(node):
            if not isinstance(sub, ast.Call):
                continue
            if _is_citations_add_construction(sub):
                builds_event = True
            if (
                isinstance(sub.func, ast.Name)
                and sub.func.id == "normalize_citations_add"
            ):
                normalizes = True
        if builds_event and not normalizes:
            problems.append(f"line {node.lineno}: {node.name}")
    return problems


def test_every_citations_add_construction_normalizes() -> None:
    problems: list[str] = []
    for path in _SRC_ROOT.rglob("*.py"):
        rel = path.relative_to(_SRC_ROOT.parent)
        for problem in _unnormalized_constructions(path.read_text(encoding="utf-8")):
            problems.append(f"{rel.as_posix()}: {problem}")
    assert not problems, (
        "Normalize citations_add payloads via "
        "common.citations_add.normalize_citations_add in the emitting "
        f"function instead of forwarding raw fields: {problems}"
    )


@pytest.mark.parametrize(
    "payload",
    [
        None,
        "oops",
        [],
        {},
        {"items": {"doc_id": "d"}, "base_index": 0, "arr_len": 1},
        {"items": 5, "base_index": 0, "arr_len": 0},
        {"items": [{"doc_id": "d"}], "base_index": -1, "arr_len": 1},
        {"items": [{"doc_id": "d"}], "base_index": "x", "arr_len": 1},
        {"items": [{"doc_id": "d"}], "base_index": True, "arr_len": 1},
        {"items": [{"doc_id": "d"}], "base_index": 1.5, "arr_len": 2},
        {"items": [{"doc_id": "d"}], "base_index": {"bad": 1}, "arr_len": 1},
        {"items": [{"doc_id": "d"}], "base_index": 0, "arr_len": True},
        {"items": [{"doc_id": "d"}], "base_index": 0, "arr_len": "1"},
        {"items": [{"doc_id": "d"}], "base_index": 0, "arr_len": 0},
        # Missing arr_len must not default to an authoritative shrink-to-0.
        {"items": [], "base_index": 0},
        {"items": [{"doc_id": "d"}], "base_index": 0.0, "arr_len": 1.5},
        {"items": [{"doc_id": "d"}, {"doc_id": "e"}], "base_index": 1, "arr_len": 2},
    ],
)
def test_malformed_batches_normalize_to_none(payload: Any) -> None:
    assert normalize_citations_add(payload) is None


def test_valid_batches_normalize_to_the_wire_contract() -> None:
    payload = {
        "items": [{"doc_id": "d"}, "oops", {"doc_id": "e"}],
        "base_index": 1.0,
        "arr_len": 4,
        "attempt": 2,
    }
    # Non-dict items keep their slot as {} placeholders (round-12 pin):
    # filtering them would shift later items into wrong citation slots.
    assert normalize_citations_add(payload) == {
        "items": [{"doc_id": "d"}, {}, {"doc_id": "e"}],
        "base_index": 1,
        "arr_len": 4,
        "attempt": 2,
    }
    # Authoritative empty shrink stays valid: items=[], arr_len=0.
    assert normalize_citations_add({"items": [], "base_index": 0, "arr_len": 0}) == {
        "items": [],
        "base_index": 0,
        "arr_len": 0,
        "attempt": 0,
    }
    # Integral-float arr_len coerces exactly like base_index at every
    # boundary (normalizer, payload wrapper, and merge alike).
    assert normalize_citations_add(
        {"items": [{"doc_id": "d"}], "base_index": 0.0, "arr_len": 3.0}
    ) == {"items": [{"doc_id": "d"}], "base_index": 0, "arr_len": 3, "attempt": 0}
    # Non-int attempts degrade to 0 instead of leaking producer types.
    degraded = normalize_citations_add(
        {"items": [], "base_index": 0, "arr_len": 0, "attempt": "x"}
    )
    assert degraded is not None
    assert degraded["attempt"] == 0


def test_consumer_agrees_missing_arr_len_never_shrinks_to_zero() -> None:
    """An omitted arr_len is dropped on the wire and a no-op for legacy
    chunks in the consumer wrapper; only an explicit arr_len=0 shrinks."""
    from ui.components.streaming_core import _merge_citations_add_payload

    existing = [{"doc_id": "keep-me", "page": 1}]
    assert normalize_citations_add({"items": [], "base_index": 0}) is None
    merged, _ = _merge_citations_add_payload(
        list(existing), {"items": [], "attempt": 0}, None, 0
    )
    assert merged == existing
    # Integral-float arr_len applies (truncating to its own length), it is
    # not dropped wholesale by one boundary and applied by another.
    merged_float, _ = _merge_citations_add_payload(
        list(existing),
        {"items": [{"doc_id": "d", "page": 2}], "base_index": 0, "arr_len": 1.0},
        None,
        0,
    )
    assert merged_float == [{"doc_id": "d", "page": 2}]


@pytest.mark.parametrize(
    "payload",
    [
        {"items": [{"doc_id": "d"}], "base_index": -1, "arr_len": 1},
        {"items": "d1", "base_index": 0, "arr_len": 1},
        {"items": [{"doc_id": "d"}], "base_index": 0, "arr_len": True},
        {"items": [{"doc_id": "d"}], "base_index": 0, "arr_len": 0},
    ],
)
def test_wire_drops_malformed_batches_instead_of_forwarding(payload: Any) -> None:
    chunk = SimpleNamespace(citations_add=payload, content="hi")
    events = chunk_to_stream_events(chunk)
    assert [e.type for e in events] == ["message"]


def test_wire_forwards_normalized_batches() -> None:
    chunk = SimpleNamespace(
        citations_add={
            "items": [{"doc_id": "d"}],
            "base_index": 0.0,
            "arr_len": 1,
            "attempt": 0,
        }
    )
    events = chunk_to_stream_events(chunk)
    assert [e.type for e in events] == ["citations_add"]
    assert events[0].payload == {
        "items": [{"doc_id": "d"}],
        "base_index": 0,
        "arr_len": 1,
        "attempt": 0,
    }


def test_gate_rejects_the_pre_fix_wire_forwarding() -> None:
    """The gate must fail on the real pre-fix stream_pipeline shape."""
    old_wire = (
        "def chunk_to_stream_events(chunk):\n"
        "    citations_add = getattr(chunk, 'citations_add', None)\n"
        "    if isinstance(citations_add, dict) and citations_add:\n"
        "        events.append(StreamEvent('citations_add', {\n"
        "            'items': citations_add.get('items', []),\n"
        "            'base_index': citations_add.get('base_index', 0),\n"
        "            'arr_len': citations_add.get('arr_len', 0),\n"
        "            'attempt': citations_add.get('attempt', 0),\n"
        "        }))\n"
    )
    assert _unnormalized_constructions(old_wire), "old raw forwarding must be rejected"
