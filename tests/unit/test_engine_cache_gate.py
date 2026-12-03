"""Keep the engine cache bound to the build that produced it.

The engine cache bound a late build to a newer upload four times
(``1ff4700``, ``a370d44``, ``a0ee09e``, ``0db2ddb``). The old API let
``set_engine`` fall back to the session's *current* ``file_hash``; a worker
finishing after a new upload then stamped the old engine with the new hash.

This gate checks both halves of the contract:
- ``set_engine`` requires an explicit hash and never reads session state.
- Every call site passes a hash expression that does not come from the session.
"""

from __future__ import annotations

import ast
import inspect
import pathlib
import textwrap

from cache.vector_cache import EngineCacheManager

_SRC_ROOT = pathlib.Path(__file__).resolve().parents[2] / "src"


def _definition_violations(source: str) -> list[str]:
    """Reject a ``set_engine`` that defaults to or reads the session hash."""
    tree = ast.parse(source)
    problems: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if node.name != "set_engine":
            continue
        args = node.args
        if not args.args:
            problems.append("set_engine has no parameters")
            continue
        positional = args.args
        indexed = {arg.arg: i for i, arg in enumerate(positional)}
        first_default = len(positional) - len(args.defaults)
        if "file_hash" not in indexed:
            problems.append("set_engine has no file_hash parameter")
        elif indexed["file_hash"] >= first_default:
            problems.append("set_engine must not default file_hash")
        body = ast.get_source_segment(source, node) or ""
        if "SessionManager.get" in body and "file_hash" in body:
            problems.append("set_engine must not read the session file_hash")
    return problems


def _call_violations(source: str) -> list[str]:
    """Reject call sites that omit the hash or derive it from session state."""
    tree = ast.parse(source)
    problems: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = node.func.attr if isinstance(node.func, ast.Attribute) else None
        if name != "set_engine":
            continue
        explicit = None
        if len(node.args) >= 3:
            explicit = node.args[2]
        for kw in node.keywords:
            if kw.arg == "file_hash":
                explicit = kw.value
        if explicit is None:
            problems.append("set_engine call omits the owning build file_hash")
            continue
        expr = ast.unparse(explicit)
        if "SessionManager" in expr or "session" in expr.lower():
            problems.append(
                f"set_engine must receive the build hash, not session state: {expr}"
            )
    return problems


def test_set_engine_definition_never_falls_back_to_session_state() -> None:
    source = textwrap.dedent(inspect.getsource(EngineCacheManager.set_engine))
    assert not _definition_violations(source), (
        "EngineCacheManager.set_engine must require the build hash; see "
        "tests/unit/test_engine_cache_gate.py"
    )


def test_every_set_engine_call_passes_a_build_hash() -> None:
    problems: list[str] = []
    for path in _SRC_ROOT.rglob("*.py"):
        rel = path.relative_to(_SRC_ROOT.parent)
        for problem in _call_violations(path.read_text(encoding="utf-8")):
            problems.append(f"{rel}: {problem}")
    assert not problems, problems


def test_gate_rejects_the_pre_fix_implementation() -> None:
    """The gate must fail on the old default-and-fallback implementation."""
    old = textwrap.dedent(
        """
        @staticmethod
        def set_engine(session_id: str, engine: Any, file_hash: str | None = None):
            file_hash = file_hash or SessionManager.get(
                "file_hash", session_id=session_id
            )
        """
    )
    assert _definition_violations(old), "old session fallback must be rejected"
