"""Sanitize every SSE wire payload at the encoder choke point.

Wire sanitization drifted branch by branch: each interrogate round found
one more event field that crashed the orjson encoder (``642ac64`` wire type
guards, ``75e69e4``/``8c7cc0b`` unserializable drops, ``d21ca86``/
``8d501fb`` in-place sanitize, ``eb9ce91`` orjson-contract probes,
``825eef1`` scalar coercion, ``f27cd1c`` sources shape). Every branch had
to remember its own guard, and ``format_sse_event`` still dumped raw
payloads. ``api.sse_helpers.json_sanitize`` is now the only sanitizer and
``format_sse_event`` applies it to every payload before encoding, so a
producer-side miss cannot crash the stream. This gate fails any other
``orjson.dumps`` call under ``src/api``.
"""

from __future__ import annotations

import ast
import json
import pathlib
import textwrap

from api.sse_helpers import ServerSentEventsHandler, json_sanitize

_API_ROOT = pathlib.Path(__file__).resolve().parents[2] / "src" / "api"
_OWNER = pathlib.Path("sse_helpers.py")


def _dumps_violations(source: str) -> list[str]:
    """Return one message per ``orjson.dumps`` call in ``source``."""
    problems: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if (
            isinstance(func, ast.Attribute)
            and func.attr == "dumps"
            and isinstance(func.value, ast.Name)
            and func.value.id == "orjson"
        ):
            problems.append(f"line {node.lineno}: raw orjson.dumps")
    return problems


def test_only_the_sse_encoder_module_calls_orjson_dumps() -> None:
    problems: list[str] = []
    for path in _API_ROOT.rglob("*.py"):
        rel = path.relative_to(_API_ROOT)
        if rel == _OWNER:
            continue
        for problem in _dumps_violations(path.read_text(encoding="utf-8")):
            problems.append(f"{rel}: {problem}")
    assert not problems, (
        "Sanitize wire payloads via api.sse_helpers.json_sanitize instead "
        f"of encoding raw values with orjson.dumps: {problems}"
    )


def _data_payload(frame: str) -> dict:
    for line in frame.splitlines():
        if line.startswith("data: "):
            return json.loads(line[len("data: ") :])
    raise AssertionError(f"no data line in frame: {frame!r}")


def test_format_sse_event_sanitizes_unserializable_payloads() -> None:
    frame = ServerSentEventsHandler.format_sse_event(
        "message",
        {"good": 1, "bad_set": {1, 2}, "bad_obj": object(), 3: "non-str key"},
    )
    assert _data_payload(frame) == {"good": 1, "bad_set": None, "bad_obj": None}


def test_format_sse_event_survives_circular_payloads() -> None:
    cyclic: dict = {"name": "loop"}
    cyclic["self"] = cyclic
    frame = ServerSentEventsHandler.format_sse_event("message", cyclic)
    assert _data_payload(frame) == {"name": "loop", "self": None}


def test_json_sanitize_preserves_shared_subobjects_and_list_slots() -> None:
    shared = {"x": 1}
    # A shared (non-cyclic) sub-object stays at every reference.
    assert json_sanitize({"a": shared, "b": shared}) == {
        "a": {"x": 1},
        "b": {"x": 1},
    }
    # List slots are positional: sanitize in place, never drop an item.
    assert json_sanitize([{"ok": 1}, {1, 2}, {"ok": 2}]) == [
        {"ok": 1},
        None,
        {"ok": 2},
    ]
    # Tuples become lists (JSON arrays); non-str keys drop, rest survives.
    assert json_sanitize({"t": (1, {2, 3}), 9: "drop"}) == {"t": [1, None]}


def test_gate_rejects_the_pre_fix_implementations() -> None:
    """The per-branch raw-dump shapes must fail the detector."""
    old_stream_branch = textwrap.dedent(
        """
        def chunk_to_stream_events(chunk):
            payload = {"documents": list(chunk.metadata["documents"])}
            return f"data: {orjson.dumps(payload).decode('utf-8')}\\n\\n"
        """
    )
    old_deps_probe = textwrap.dedent(
        """
        def _doc_to_source(doc):
            try:
                orjson.dumps(doc.metadata["page_coords"])
            except (TypeError, ValueError):
                return {}
        """
    )
    assert _dumps_violations(old_stream_branch)
    assert _dumps_violations(old_deps_probe)
