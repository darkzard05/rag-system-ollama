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
wire-encoding call under ``src/api``.

Resolution is scope-aware over imports and assignments, so a renamed or
indirect encoder cannot slip through:

- ``orjson.dumps`` under its real name or any ``import orjson as X`` /
  ``import json as J`` module alias,
- ``from orjson import dumps`` / ``from json import dumps`` bare names
  (including ``as`` renames and local ``d = dumps`` re-aliases),
- local module aliases (``oj = orjson``) and ``getattr(module, "dumps")``
  call references.

The stdlib ``json.dumps`` has the same strict-encoder contract
(sets/cycles/arbitrary objects crash every one of them), so the owner
choke point stays the only encoder.
"""

from __future__ import annotations

import ast
import json
import pathlib
import textwrap

from api.sse_helpers import ServerSentEventsHandler, json_sanitize

_API_ROOT = pathlib.Path(__file__).resolve().parents[2] / "src" / "api"
_OWNER = pathlib.Path("sse_helpers.py")
_ENCODER_MODULES = frozenset({"orjson", "json"})


class _Env:
    """Per-scope aliases for encoder modules and dump callables."""

    def __init__(
        self,
        modules: dict[str, str] | None = None,
        callables: dict[str, str] | None = None,
    ) -> None:
        self.modules = dict(modules or {})
        self.callables = dict(callables or {})

    def copy(self) -> _Env:
        return _Env(self.modules, self.callables)


def _default_env() -> _Env:
    # Proof fixtures may omit the import line; both module names are flagged
    # under their real names regardless (the pre-hardening contract).
    return _Env(modules={"orjson": "orjson", "json": "json"})


def _is_dead_test(test: ast.expr) -> bool:
    return isinstance(test, ast.Constant) and not test.value


def _scope_parts(scope: ast.AST) -> tuple[list[ast.AST], list[ast.AST]]:
    own: list[ast.AST] = []
    children: list[ast.AST] = []

    def visit(current: ast.AST) -> None:
        if current is not scope and isinstance(
            current, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
        ):
            if not isinstance(current, ast.Lambda):
                children.append(current)
            return
        if isinstance(current, ast.If) and _is_dead_test(current.test):
            for child in current.orelse:
                visit(child)
            return
        if isinstance(current, ast.While) and _is_dead_test(current.test):
            for child in current.orelse:
                visit(child)
            return
        if current is not scope:
            own.append(current)
        for child in ast.iter_child_nodes(current):
            visit(child)

    visit(scope)
    return own, children


def _module_ref(expr: ast.AST, env: _Env) -> str | None:
    if isinstance(expr, ast.Name):
        return env.modules.get(expr.id)
    if (
        isinstance(expr, ast.Call)
        and isinstance(expr.func, ast.Name)
        and expr.func.id == "__import__"
        and expr.args
        and isinstance(expr.args[0], ast.Constant)
        and isinstance(expr.args[0].value, str)
        and expr.args[0].value in _ENCODER_MODULES
    ):
        return expr.args[0].value
    return None


def _callable_ref(expr: ast.AST, env: _Env) -> str | None:
    """Return the encoder module whose ``dumps`` ``expr`` refers to."""
    if isinstance(expr, ast.Name):
        return env.callables.get(expr.id)
    if isinstance(expr, ast.Attribute):
        if expr.attr != "dumps":
            return None
        return _module_ref(expr.value, env)
    if (
        isinstance(expr, ast.Call)
        and isinstance(expr.func, ast.Name)
        and expr.func.id == "getattr"
        and len(expr.args) >= 2
        and isinstance(expr.args[1], ast.Constant)
        and expr.args[1].value == "dumps"
    ):
        return _module_ref(expr.args[0], env)
    return None


def _label_for(module: str) -> str:
    if module == "orjson":
        return "raw orjson.dumps"
    return "raw json.dumps wire encoding (use the owner choke point)"


def _iter_assignments(node: ast.AST):
    if isinstance(node, ast.Assign):
        yield node.targets, node.value
    elif isinstance(node, (ast.AnnAssign, ast.NamedExpr)) and node.value is not None:
        yield [node.target], node.value


def _apply_imports(nodes: list[ast.AST], env: _Env) -> None:
    for node in nodes:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in _ENCODER_MODULES:
                    env.modules[alias.asname or alias.name] = alias.name
        elif isinstance(node, ast.ImportFrom) and node.module in _ENCODER_MODULES:
            for alias in node.names:
                if alias.name == "*":
                    continue
                if alias.name == "dumps":
                    env.callables[alias.asname or alias.name] = node.module


def _apply_aliases(nodes: list[ast.AST], env: _Env) -> None:
    for _ in range(8):
        before = (dict(env.modules), dict(env.callables))
        for node in nodes:
            for targets, value in _iter_assignments(node):
                names = [
                    target.id for target in targets if isinstance(target, ast.Name)
                ]
                if not names:
                    continue
                module = _module_ref(value, env)
                callable_module = _callable_ref(value, env)
                for name in names:
                    if module is not None:
                        env.modules[name] = module
                    if callable_module is not None:
                        env.callables[name] = callable_module
        if (dict(env.modules), dict(env.callables)) == before:
            break


def _dumps_violations(source: str) -> list[str]:
    """Return one message per raw wire-encoding call in ``source``."""
    tree = ast.parse(source)
    problems: list[str] = []
    _analyze_scope(tree, _default_env(), problems)
    return problems


def _analyze_scope(scope: ast.AST, base_env: _Env, problems: list[str]) -> None:
    own, children = _scope_parts(scope)
    env = base_env.copy()
    _apply_imports(own, env)
    _apply_aliases(own, env)
    for node in own:
        if not isinstance(node, ast.Call):
            continue
        module = _callable_ref(node.func, env)
        if module is not None:
            problems.append(f"line {node.lineno}: {_label_for(module)}")
    for child in children:
        _analyze_scope(child, env, problems)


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


def test_gate_rejects_stdlib_aliases_local_aliases_and_getattr_shapes() -> None:
    """Module renames, from-import aliases, local aliases, and getattr."""
    shapes = {
        "stdlib module alias": (
            "import json as j\n\n\ndef f(payload):\n    return j.dumps(payload)\n"
        ),
        "stdlib from import": (
            "from json import dumps\n\n\ndef f(payload):\n    return dumps(payload)\n"
        ),
        "stdlib from import as": (
            "from json import dumps as jd\n\n\ndef f(payload):\n    return jd(payload)\n"
        ),
        "orjson local module alias": (
            "import orjson\n\n\nclass Enc:\n"
            "    def f(self, payload):\n        oj = orjson\n"
            "        return oj.dumps(payload)\n"
        ),
        "orjson callable alias": (
            "from orjson import dumps\n\n\ndef f(payload):\n"
            "    encoder = dumps\n    return encoder(payload)\n"
        ),
        "stdlib callable alias": (
            "import json\n\n\ndef f(payload):\n"
            "    encoder = json.dumps\n    return encoder(payload)\n"
        ),
        "getattr dumps": (
            "import orjson as oj\n\n\ndef f(payload):\n"
            '    return getattr(oj, "dumps")(payload)\n'
        ),
        "__import__ dumps": (
            'def f(payload):\n    return __import__("orjson").dumps(payload)\n'
        ),
    }
    for name, source in shapes.items():
        assert _dumps_violations(source), name


def test_gate_allows_non_encoding_and_dead_code_controls() -> None:
    """Decoding, unused references, and dead branches stay clean."""
    clean = {
        "stdlib loads": (
            "import json as j\n\n\ndef f(raw):\n    return j.loads(raw)\n"
        ),
        "orjson loads import": (
            "from orjson import loads\n\n\ndef f(raw):\n    return loads(raw)\n"
        ),
        "dead branch": (
            "def f(payload):\n"
            "    if False:\n"
            "        return json.dumps(payload)\n"
            "    return payload\n"
        ),
        "reference not called": (
            "import json\n\n\ndef f():\n    encoder = json.dumps\n    return encoder\n"
        ),
        "commented call": (
            "def f(payload):\n    # return json.dumps(payload)\n    return payload\n"
        ),
    }
    for name, source in clean.items():
        assert _dumps_violations(source) == [], name
