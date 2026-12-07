"""Keep terminal build transitions sticky and single-sourced.

A late worker overwrote a newer build outcome three times: idempotent terminal
transitions (``c1dfa65``), equal-percent phase regression (``fcfe7e8``), and a
stale finalize clobbering an already-terminal state (``7f8f986``). Each fix
patched one more transition path, so the next path could regress again.

After that first gate, the same shape recurred on paths it did not cover:
finalize accepted a stale snapshot on an identity tie (``599e6d3``), then used
a per-build token to reject it (``14effe8``); finalize resurrected a build
after reset cleared the slot (``5a84d45``); progress events from a replaced
worker overwrote the new build (``1b3a078``); and a late model-swap worker
resurrected a reset session until resets bumped a generation (``d2e92f3``).

This gate enforces the structural invariants for every write path:
- Only ``core/build_state.py`` mutates ``phase`` / ``finished_at``; every other
  module must go through ``apply_event`` / ``fail_build`` / ``cancel_build`` /
  ``complete_build``, which refuse to leave a terminal state.
- ``SessionManager.finalize_build_state`` keeps the sticky terminal guard, the
  empty-slot guard, and the per-build token guard, so a stale snapshot cannot
  replace the stored outcome or resurrect a cleared one.
- ``SessionManager.update_build_state`` rejects a token-stamped event from a
  replaced worker before applying it, and the production caller in
  ``main.py`` passes its worker token.
- Both session resets bump the session generation, and the model-swap worker
  checks that generation before writing.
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


def _function_segment(source: str, name: str) -> str:
    """Return the source segment of the first function called ``name``."""
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
            node.name == name
        ):
            return ast.get_source_segment(source, node) or ""
    return ""


def _finalize_has_sticky_guard(source: str) -> bool:
    """A finalize that stores unconditionally can clobber a newer outcome."""
    body = _function_segment(source, "finalize_build_state")
    return "is_terminal(current.phase)" in body


def _finalize_has_empty_slot_guard(source: str) -> bool:
    """A finalize after reset must not resurrect the cleared build slot."""
    body = _function_segment(source, "finalize_build_state")
    guard_at = body.find("current is None")
    store_at = body.find('st["build_state"] = stored')
    return 0 <= guard_at < store_at


def _finalize_has_token_guard(source: str) -> bool:
    """Identity-tied stale snapshots are rejected by the per-build token."""
    body = _function_segment(source, "finalize_build_state")
    return "build.build_token != current.build_token" in body


def _update_has_token_guard(source: str) -> bool:
    """Progress events from a replaced worker must be rejected pre-apply."""
    body = _function_segment(source, "update_build_state")
    guard_at = body.find("build.build_token != build_token")
    apply_at = body.find("apply_event(build, event)")
    return "build_token is not None" in body and 0 <= guard_at < apply_at


def _reset_bumps_generation(source: str, name: str) -> bool:
    body = _function_segment(source, name)
    return "_bump_session_generation(sid)" in body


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


def test_finalize_keeps_empty_slot_and_token_guards() -> None:
    source = textwrap.dedent(inspect.getsource(SessionManager.finalize_build_state))
    assert _finalize_has_empty_slot_guard(source), (
        "finalize_build_state must ignore a late finalize after reset cleared "
        "the build slot (5a84d45), not resurrect it"
    )
    assert _finalize_has_token_guard(source), (
        "finalize_build_state must reject an identity-tied stale snapshot by "
        "build_token (14effe8)"
    )


def test_update_build_state_keeps_the_worker_token_guard() -> None:
    source = textwrap.dedent(inspect.getsource(SessionManager.update_build_state))
    assert _update_has_token_guard(source), (
        "update_build_state must ignore progress events whose build_token is "
        "not the stored build's token (1b3a078)"
    )


def test_both_resets_bump_the_session_generation() -> None:
    source = (_SRC_ROOT / "core/session/manager.py").read_text(encoding="utf-8")
    for name in ("reset_all_state", "reset_conversation"):
        assert _reset_bumps_generation(source, name), (
            f"{name} must bump the session generation so late workers are "
            "stale (d2e92f3)"
        )


def test_main_workers_carry_the_identity_guards() -> None:
    source = (_SRC_ROOT / "main.py").read_text(encoding="utf-8")
    report_event = _function_segment(source, "_report_event")
    assert "build_token=worker_build_token" in report_event, (
        "main._report_event must pass the worker's build_token to "
        "update_build_state (1b3a078)"
    )
    swap_check = _function_segment(source, "_is_current_generation")
    assert "get_session_generation(session_id) == expected_generation" in swap_check, (
        "the model-swap worker must check the session generation before "
        "writing (d2e92f3)"
    )


def test_gate_rejects_the_pre_fix_finalize_and_progress_paths() -> None:
    """Each reconstructed past path must fail its matching guard check."""
    # Pre-5a84d45 finalize: sticky guard present, empty slot stored through.
    no_empty_slot = textwrap.dedent(
        """
        def finalize_build_state(cls, build, session_id=None):
            current = st.get("build_state")
            if isinstance(current, BuildState) and current is not build:
                if is_terminal(current.phase):
                    return copy.copy(current)
            st["build_state"] = stored
        """
    )
    assert _finalize_has_sticky_guard(no_empty_slot)
    assert not _finalize_has_empty_slot_guard(no_empty_slot)
    # Pre-14effe8 finalize: identity fields compared, no per-build token.
    no_token = textwrap.dedent(
        """
        def finalize_build_state(cls, build, session_id=None):
            if current is None:
                return copy.copy(build)
            if build.attempt != current.attempt:
                return copy.copy(current)
            st["build_state"] = stored
        """
    )
    assert not _finalize_has_token_guard(no_token)
    # Pre-1b3a078 progress path: event applied to whatever build is current.
    unguarded_update = textwrap.dedent(
        """
        def update_build_state(cls, event, session_id=None):
            build = st.get("build_state")
            apply_event(build, event)
        """
    )
    assert not _update_has_token_guard(unguarded_update)
    # Pre-d2e92f3 reset: state deleted and recreated with no generation bump.
    unbumped_reset = textwrap.dedent(
        """
        def reset_all_state(cls, session_id=None):
            cls.delete_session(sid)
            cls.init_session(sid)
        """
    )
    assert not _reset_bumps_generation(unbumped_reset, "reset_all_state")
