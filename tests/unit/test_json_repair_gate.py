"""Keep model-JSON repair in one helper at every LLM boundary.

The same "strict parse, then repair unescaped quotes" block was re-implemented
in ``_generate`` and ``_grade_verify`` and had to be repaired repeatedly
(``a24e0b8``, ``4f7b935``, ``df028a8``, ``5afb53d``, ``569dc7a``). Each fix
patched one copy, so another copy could drift.

``_graph_core.loads_with_repair`` is now the only supported entry point.
This gate fails any other module that calls ``_repair_json`` directly or
re-implements the strict-then-repair dance.
"""

from __future__ import annotations

import ast
import pathlib

_GRAPH_DIR = pathlib.Path(__file__).resolve().parents[2] / "src" / "core" / "graph"
_OWNER_NAME = "_graph_core.py"


def _direct_repair_calls(source: str) -> list[str]:
    tree = ast.parse(source)
    found: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = func.id if isinstance(func, ast.Name) else None
        if name == "_repair_json":
            found.append(f"line {getattr(node, 'lineno', '?')}")
    return found


def _reimplements_repair(source: str) -> bool:
    """A repair call inside a try/except is a hand-rolled copy of the helper."""
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Try):
            continue
        body = "\n".join(ast.unparse(stmt) for stmt in node.body)
        handlers = "\n".join(ast.unparse(stmt) for stmt in node.handlers)
        if (
            "json.loads" in body
            and "loads_with_repair" not in body
            and "_repair_json" in handlers
        ):
            return True
    return False


def test_only_graph_core_mentions_the_private_repair_helper() -> None:
    problems: list[str] = []
    for path in _GRAPH_DIR.rglob("*.py"):
        if path.name == _OWNER_NAME:
            continue
        source = path.read_text(encoding="utf-8")
        for where in _direct_repair_calls(source):
            problems.append(f"{path.name}: _repair_json at {where}")
        if _reimplements_repair(source):
            problems.append(f"{path.name}: re-implements strict-then-repair parse")
    assert not problems, (
        "Use core.graph._graph_core.loads_with_repair at model JSON boundaries; "
        f"private repair is single-sourced. {problems}"
    )


def test_llm_boundaries_use_the_shared_helper() -> None:
    generate = (_GRAPH_DIR / "_generate.py").read_text(encoding="utf-8")
    grade = (_GRAPH_DIR / "_grade_verify.py").read_text(encoding="utf-8")
    assert generate.count("loads_with_repair(") >= 1
    assert grade.count("loads_with_repair(") >= 2


def test_gate_rejects_the_pre_fix_parse_block() -> None:
    """The gate must fail on the old copy-pasted repair block."""
    old = """
    try:
        return json.loads(json_str)
    except json.JSONDecodeError:
        repaired = _repair_json(json_str)
        if repaired is not None:
            return json.loads(repaired)
        raise
    """
    tree_source = "\n".join(line[4:] for line in old.splitlines())
    assert _direct_repair_calls(tree_source)
    assert _reimplements_repair(tree_source)
