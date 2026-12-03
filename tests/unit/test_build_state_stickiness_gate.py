"""Keep terminal build transitions sticky and single-sourced.

A late worker overwrote a newer build outcome three times: idempotent terminal
transitions (``c1dfa65``), equal-percent phase regression (``fcfe7e8``), and a
stale finalize clobbering an already-terminal state (``7f8f986``). Each fix
patched one more transition path, so the next path could regress again.

This gate enforces the two structural invariants that made the class stop
recurring:
- Only ``core/build_state.py`` mutates ``phase`` / ``finished_at``; every other
  module must go through ``apply_event`` / ``fail_build`` / ``cancel_build`` /
  ``complete_build``, which refuse to leave a terminal state.
- ``SessionManager.finalize_build_state`` keeps the sticky terminal guard, so a
  stale snapshot cannot replace the stored terminal outcome.
"""

from __future__ import annotations

import ast
import inspect
import pathlib
import textwrap

from core.session import SessionManager

_SRC_ROOT = pathlib.Path(__file__).resolve().parents[2] / "src"
_OWNER = "core/build_state.py"
_MUTATED_FIELDS = ("phase", "finished_at")


def _is_build_state_owner(rel_path: pathlib.Path) -> bool:
    return rel_path.as_posix().endswith(_OWNER)


def _direct_mutations(source: str) -> list[str]:
    """Return ``<target>.<field> = ...`` assignments outside the SSoT module."""
    tree = ast.parse(source)
    problems: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        for target in targets:
            if not isinstance(target, ast.Attribute):
                continue
            if target.attr not in _MUTATED_FIELDS:
                continue
            problems.append(
                f"{ast.unparse(target)} = ... (line {getattr(node, 'lineno', '?')})"
            )
    return problems


def _finalize_has_sticky_guard(source: str) -> bool:
    """A finalize that stores unconditionally can clobber a newer outcome."""
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name != "finalize_build_state":
                continue
            body = ast.get_source_segment(source, node) or ""
            return "is_terminal(current.phase)" in body
    return False


def test_only_build_state_module_mutates_terminal_fields() -> None:
    problems: list[str] = []
    for path in _SRC_ROOT.rglob("*.py"):
        rel = path.relative_to(_SRC_ROOT)
        if _is_build_state_owner(rel):
            continue
        for problem in _direct_mutations(path.read_text(encoding="utf-8")):
            problems.append(f"{rel.as_posix()}: {problem}")
    assert not problems, (
        "Mutate BuildState through apply_event/fail_build/cancel_build/"
        f"complete_build, not direct assignment: {problems}"
    )


def test_finalize_build_state_keeps_the_sticky_terminal_guard() -> None:
    source = textwrap.dedent(inspect.getsource(SessionManager.finalize_build_state))
    assert _finalize_has_sticky_guard(source), (
        "finalize_build_state must ignore a non-identical build when the stored "
        "state is already terminal (RT-R2-001); see "
        "tests/unit/test_build_state.py"
    )


def test_gate_rejects_the_pre_sticky_finalize() -> None:
    """The gate must fail on the real pre-``7f8f986`` implementation."""
    old = textwrap.dedent(
        """
        def finalize_build_state(cls, build, session_id=None):
            st = cls._get_state(session_id)
            st["build_state"] = build
            st["rebuild_cancelled"] = build.phase == BuildPhase.CANCELLED
        """
    )
    assert not _finalize_has_sticky_guard(old), (
        "an unconditional finalize must be rejected"
    )
