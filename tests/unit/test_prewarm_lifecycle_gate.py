"""Keep prewarm callback/future lifecycle single-owned and guard-complete.

Prewarm coordinates were fixed repeatedly across session, turn, reset, and hash
boundaries: turn/callback scoping (``eecde3e``, ``eaa4463``), conversation-reset
discard (``2a1ce27``, ``51da415``), cross-session ownership (``d40c0de``),
submission-time hash capture (``2335338``, ``f152c2c``), and shared-future
rehydration (``985fdb6``, ``608b05c``). Each fix added a guard in one place, so
the next missing guard regressed another boundary.

This gate pins the structural invariants that keep the class closed:
- Prewarm registry globals are mutated only inside ``reference_plan.py``.
- Done callbacks must check turn/reset validity and the active plan hash before
  hydrating.
- Hydration must prefer the submission-time ``file_hash`` over session state.
"""

from __future__ import annotations

import ast
import pathlib
import textwrap

_SRC_ROOT = pathlib.Path(__file__).resolve().parents[2] / "src"
_OWNER = "ui/components/reference_plan.py"
_GLOBALS = (
    "_ACTIVE_PLANS",
    "_PREWARM_FUTURES",
    "_PREWARM_FILE_HASH",
    "_PREWARM_PLAN_HASH",
    "_PREWARM_CALLBACK_ATTACHED",
    "_DOCS_SIG_CACHE",
)


def _is_owner(rel_path: pathlib.Path) -> bool:
    return rel_path.as_posix().endswith(_OWNER)


def _mutates_global(node: ast.AST, names: tuple[str, ...]) -> bool:
    targets: list[ast.AST] = []
    if isinstance(node, ast.Assign):
        targets = list(node.targets)
    elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
        targets = [node.target]
    elif isinstance(node, ast.Call):
        func = node.func
        if (
            isinstance(func, ast.Attribute)
            and isinstance(func.value, ast.Name)
            and func.value.id in names
            and func.attr in {"add", "clear", "discard", "pop", "setdefault", "update"}
        ):
            return True
        if isinstance(func, ast.Name) and func.id in names:
            return False
    for target in targets:
        if isinstance(target, ast.Name) and target.id in names:
            return True
        if (
            isinstance(target, ast.Subscript)
            and isinstance(target.value, ast.Name)
            and target.value.id in names
        ):
            return True
    return False


def _global_mutations(source: str) -> list[str]:
    tree = ast.parse(source)
    problems: list[str] = []
    for node in ast.walk(tree):
        if _mutates_global(node, _GLOBALS):
            problems.append(f"line {getattr(node, 'lineno', '?')}")
    return problems


def _function_source(source: str, name: str) -> str | None:
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == name
        ):
            return ast.get_source_segment(source, node)
    return None


def _attach_has_required_guards(source: str) -> bool:
    body = _function_source(source, "_attach_prewarm_done_callback")
    if body is None:
        return False
    return all(
        token in body
        for token in (
            "pre_persistence",
            "turn_found",
            "plan_hash != plan_hash",
            "_make_prewarm_done_callback",
        )
    )


def _hydrate_prefers_submitted_hash(source: str) -> bool:
    body = _function_source(source, "_make_prewarm_done_callback")
    if body is None:
        return False
    # Must stamp with the submission-time hash. A completion-time session
    # read is allowed only as a guard under the None check: hydrate only
    # when the session is still hashless, never stamp a newer document.
    guard_at = body.find("resolved_hash is None")
    read_at = body.find('SessionManager.get("file_hash"')
    return "resolved_hash = file_hash" in body and guard_at >= 0 and read_at > guard_at


def test_prewarm_registry_globals_are_single_owned() -> None:
    problems: list[str] = []
    for path in _SRC_ROOT.rglob("*.py"):
        rel = path.relative_to(_SRC_ROOT)
        if _is_owner(rel):
            continue
        for where in _global_mutations(path.read_text(encoding="utf-8")):
            problems.append(f"{rel.as_posix()}: {where}")
    assert not problems, (
        "Mutate prewarm registries only inside ui/components/reference_plan.py; "
        f"external writes reopen cross-session/turn lifecycle drift: {problems}"
    )


def test_attach_callback_keeps_turn_reset_and_plan_guards() -> None:
    source = (_SRC_ROOT / _OWNER).read_text(encoding="utf-8")
    assert _attach_has_required_guards(source), (
        "_attach_prewarm_done_callback must reject stale/reset turns and plan-hash "
        "mismatches before hydrating; see test_interrogate_reference_plan.py"
    )


def test_hydration_prefers_submission_time_file_hash() -> None:
    source = (_SRC_ROOT / _OWNER).read_text(encoding="utf-8")
    assert _hydrate_prefers_submitted_hash(source), (
        "_make_prewarm_done_callback must stamp annotations with the submission-time "
        "file_hash and skip hydration when none was captured but the session gained one"
    )


def test_gate_rejects_callback_without_lifecycle_guards() -> None:
    old = textwrap.dedent(
        """
        def _attach_prewarm_done_callback(fut, sid, msg_id, docs_signature, plan_hash, file_hash):
            fut.add_done_callback(_make_prewarm_done_callback(sid, docs_signature, file_hash))
        """
    )
    assert not _attach_has_required_guards(old)


def test_gate_rejects_completion_time_hash_read() -> None:
    old = textwrap.dedent(
        """
        def _make_prewarm_done_callback(sid, docs_signature, file_hash=None):
            def _on_done(fut):
                resolved_hash = SessionManager.get("file_hash", None, sid)
                return resolved_hash
            return _on_done
        """
    )
    assert not _hydrate_prefers_submitted_hash(old)
