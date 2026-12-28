"""Sanitize every SSE wire payload at the encoder choke point.

Wire sanitization drifted branch by branch: each interrogate round found
one more event field that crashed the orjson encoder (``642ac64`` wire type
guards, ``75e69e4``/``8c7cc0b`` unserializable drops, ``d21ca86``/
``8d501fb`` in-place sanitize, ``eb9ce91`` orjson-contract probes,
``825eef1`` scalar coercion, ``f27cd1c`` sources shape). Every branch had
to remember its own guard, and ``format_sse_event`` still dumped raw
payloads. ``api.sse_helpers.json_sanitize`` is now the only sanitizer and
``format_sse_event`` applies it to every payload before encoding, so a
producer-side miss cannot crash the stream. This gate fails any other raw
wire-encoding call under ``src/api``: ``orjson.dumps`` under its real name,
under any ``import orjson as X`` alias, as a bare ``from orjson import
dumps`` name, and the stdlib ``json.dumps`` — the same strict-encoder
contract (sets/cycles/arbitrary objects crash every one of them), so the
owner choke point stays the only encoder. The alias tracking was added when
an audit found that a name-literal-only check is one ``import orjson as oj``
away from silence; neither alias form nor stdlib dumps exists in ``src/api``
outside the owner today.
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
    """Return one message per raw wire-encoding call in ``source``.

    Covers ``orjson.dumps`` under the real name (implicit root — proof
    fixtures may omit the import line), under ``import orjson as X``
    aliases, as ``from orjson import dumps`` bare names (only when the
    module actually imports them, so an unrelated ``dumps`` helper cannot
    false-positive), and stdlib ``json.dumps``.
    """
    tree = ast.parse(source)
    orjson_roots = {"orjson"}
    orjson_bare: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "orjson":
                    orjson_roots.add(alias.asname or "orjson")
        elif isinstance(node, ast.ImportFrom) and node.module == "orjson":
            for alias in node.names:
                orjson_bare.add(alias.asname or alias.name)
    problems: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        label: str | None = None
        if isinstance(func, ast.Attribute) and func.attr == "dumps":
            if isinstance(func.value, ast.Name) and func.value.id in orjson_roots:
                label = "raw orjson.dumps"
            elif isinstance(func.value, ast.Name) and func.value.id == "json":
                label = "raw json.dumps wire encoding (use the owner choke point)"
        elif isinstance(func, ast.Name) and func.id in orjson_bare:
            label = f"raw {func.id}() (orjson import) wire encoding"
        if label:
            problems.append(f"line {node.lineno}: {label}")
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


def test_gate_rejects_aliased_and_stdlib_encoder_shapes() -> None:
    """Every bypass around the name-literal check must fail."""
    aliased = "import orjson as oj\n\n\ndef f(payload):\n    return oj.dumps(payload)\n"
    from_import = (
        "from orjson import dumps\n\n\ndef f(payload):\n    return dumps(payload)\n"
    )
    stdlib = "import json\n\n\ndef f(payload):\n    return json.dumps(payload)\n"
    for source in (aliased, from_import, stdlib):
        assert _dumps_violations(source), source
    # Control: decoding (loads) is not wire encoding and stays clean, as does
    # a bare dumps() call in a module that never imports orjson.
    clean_loads = "import json\n\n\ndef f(raw):\n    return json.loads(raw)\n"
    clean_bare = "def dumps(x):\n    return x\n\n\ndef f(x):\n    return dumps(x)\n"
    assert _dumps_violations(clean_loads) == []
    assert _dumps_violations(clean_bare) == []
