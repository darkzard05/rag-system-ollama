"""Pin one malformed-batch decision for ``citations_add`` at every boundary.

The malformed-field rules were fixed in the UI consumer first and then copied
into a "mirror" normalizer (``c122e67``, ``12c0d43``, ``4c16308``, ``2dab8d8``,
``589890d``, ``02de40b``, ``6bf9917``, ``9b0dff3``, ``0ee29b1``, ``41884bb``,
``8eabe29``). The two copies still had to be edited in lockstep — round-12
slot placeholders existed in the normalizer while the merge re-derived the
rules inline.

``common.citations_add.parse_citations_add_batch`` now owns the field
validation; both ``normalize_citations_add`` and
``ui.components.streaming_core.merge_citations_add`` call it. This gate rejects
any re-derived field parsing in either function and pins agreement across the
raw/normalized consumer paths.

It runs locally and in CI as part of ``pytest tests/unit``.
"""

from __future__ import annotations

import ast
import pathlib
from typing import Any

import pytest

from common.citations_add import (
    normalize_citations_add,
    parse_citations_add_batch,
)
from ui.components.streaming_core import (
    _merge_citations_add_payload,
    merge_citations_add,
)

_SRC_ROOT = pathlib.Path(__file__).resolve().parents[2] / "src"
_CITATIONS_SOURCE = _SRC_ROOT / "common" / "citations_add.py"
_UI_SOURCE = _SRC_ROOT / "ui" / "components" / "streaming_core.py"
_RAW_FIELDS = {"items", "base_index", "arr_len"}
_DECISION_OWNER = "parse_citations_add_batch"
_INTEGRAL_HELPERS = {"parse_citations_add_batch", "_parse_integral_int"}


def _top_functions(source: str) -> dict[str, ast.FunctionDef]:
    tree = ast.parse(source)
    return {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}


def _all_functions(tree: ast.AST) -> list[ast.FunctionDef]:
    return [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)]


def _calls_named(node: ast.AST, name: str) -> bool:
    return any(
        isinstance(sub, ast.Call)
        and isinstance(sub.func, ast.Name)
        and sub.func.id == name
        for sub in ast.walk(node)
    )


def _decision_duplication_problems(source: str, fn_name: str) -> list[str]:
    fn = _top_functions(source).get(fn_name)
    if fn is None:
        return [f"{fn_name}: missing"]
    problems: list[str] = []
    if not _calls_named(fn, _DECISION_OWNER):
        problems.append(f"{fn_name}: does not call {_DECISION_OWNER}")
    for node in ast.walk(fn):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "is_integer"
        ):
            problems.append(f"{fn_name}: re-derives integral-float parse")
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "isinstance"
            and node.args
            and isinstance(node.args[0], ast.Name)
            and node.args[0].id in _RAW_FIELDS
        ):
            problems.append(f"{fn_name}: validates raw field {node.args[0].id} inline")
    return problems


def _integral_parse_owners(source: str) -> list[str]:
    tree = ast.parse(source)
    owners: list[str] = []
    for fn in _all_functions(tree):
        for node in ast.walk(fn):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "is_integer"
            ):
                owners.append(fn.name)
    return sorted(set(owners))


def test_only_the_shared_parser_derives_the_malformed_decision() -> None:
    problems = _decision_duplication_problems(
        _CITATIONS_SOURCE.read_text(encoding="utf-8"), "normalize_citations_add"
    )
    problems.extend(
        _decision_duplication_problems(
            _UI_SOURCE.read_text(encoding="utf-8"), "merge_citations_add"
        )
    )
    assert not problems, (
        "Both boundaries must call common.citations_add.parse_citations_add_batch "
        f"instead of re-deriving malformed rules: {problems}"
    )


def test_integral_float_parsing_has_one_owner() -> None:
    owners = set(_integral_parse_owners(_CITATIONS_SOURCE.read_text(encoding="utf-8")))
    owners.update(_integral_parse_owners(_UI_SOURCE.read_text(encoding="utf-8")))
    assert owners <= _INTEGRAL_HELPERS, (
        "Integral-float batch parsing must live in common.citations_add only: "
        f"{sorted(owners)}"
    )
    assert "_parse_integral_int" in owners


def test_gate_rejects_the_pre_fix_mirrored_merge_parser() -> None:
    old_merge = """\
def merge_citations_add(incr, *, items, base_index, arr_len, valid_ids=None):
    items_malformed = not isinstance(items, (list, tuple))
    if isinstance(base_index, bool):
        base_valid = False
    elif isinstance(base_index, float) and base_index.is_integer():
        base = int(base_index)
    elif isinstance(base_index, int):
        base = base_index
    if isinstance(arr_len, bool):
        arr_len_int = None
    elif isinstance(arr_len, int):
        arr_len_int = arr_len
    elif isinstance(arr_len, float) and arr_len.is_integer():
        arr_len_int = int(arr_len)
    malformed_batch = items_malformed or arr_len_int < base + len(items)
    return list(incr)
"""
    old_normalize = """\
def normalize_citations_add(payload):
    if not isinstance(payload, dict):
        return None
    base_raw = payload.get("base_index", 0)
    if isinstance(base_raw, float):
        if not base_raw.is_integer():
            return None
    return payload
"""
    assert _decision_duplication_problems(old_merge, "merge_citations_add")
    assert _decision_duplication_problems(old_normalize, "normalize_citations_add")
    assert "merge_citations_add" in _integral_parse_owners(old_merge)


_MALFORMED_PAYLOADS: list[Any] = [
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
    {"items": [], "base_index": 0},
    {"items": [{"doc_id": "d"}], "base_index": 0.0, "arr_len": 1.5},
    {"items": [{"doc_id": "d"}, {"doc_id": "e"}], "base_index": 1, "arr_len": 2},
]

_VALID_PAYLOADS: list[dict[str, Any]] = [
    {"items": [], "base_index": 0, "arr_len": 0, "attempt": 0},
    {"items": [{"doc_id": "d"}], "base_index": 0, "arr_len": 1, "attempt": 0},
    {"items": [{"doc_id": "d"}], "base_index": 1.0, "arr_len": 3.0, "attempt": 2},
    {
        "items": [{"doc_id": "d"}, "oops", {"doc_id": "e"}],
        "base_index": 0,
        "arr_len": 3,
        "attempt": 1,
    },
]


@pytest.mark.parametrize("payload", _MALFORMED_PAYLOADS)
def test_normalizer_and_batch_parser_agree_on_malformed(payload: Any) -> None:
    assert normalize_citations_add(payload) is None
    if isinstance(payload, dict):
        assert (
            parse_citations_add_batch(
                payload.get("items"),
                payload.get("base_index", 0),
                payload.get("arr_len"),
            )
            is None
        )


@pytest.mark.parametrize("payload", _MALFORMED_PAYLOADS)
def test_merge_keeps_existing_citations_for_every_malformed_payload(
    payload: Any,
) -> None:
    existing = [{"doc_id": "keep", "page": 1}]
    if isinstance(payload, dict):
        merged = merge_citations_add(
            list(existing),
            items=payload.get("items"),
            base_index=payload.get("base_index", 0),
            arr_len=payload.get("arr_len"),
        )
        assert merged == existing
    wrapped, _attempt = _merge_citations_add_payload(list(existing), payload, None, 0)
    assert wrapped == existing


@pytest.mark.parametrize("payload", _VALID_PAYLOADS)
def test_wire_normalized_and_raw_payloads_merge_identically(
    payload: dict[str, Any],
) -> None:
    normalized = normalize_citations_add(payload)
    assert normalized is not None
    existing = [{"doc_id": "keep", "page": 1, "section": "s", "text_span": "t"}]
    raw_merged, raw_attempt = _merge_citations_add_payload(
        list(existing), payload, None, payload.get("attempt")
    )
    norm_merged, norm_attempt = _merge_citations_add_payload(
        list(existing), normalized, None, payload.get("attempt")
    )
    assert (raw_merged, raw_attempt) == (norm_merged, norm_attempt)
