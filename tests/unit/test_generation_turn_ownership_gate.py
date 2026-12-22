"""Generation-turn flag ownership must stay behind SessionManager.

The same generation-flag mistake recurred across streaming and RAG boundaries:

- success/error paths cleared ``is_generating_answer`` directly, letting a
  stale worker clear a newer turn's flag (``bf4e5c1``);
- concurrent turns shared one flag without refcounting, so the first finisher
  idled a session whose other turn was still running (``6bcce03`` streaming,
  ``fd18fa1`` rag_core).

Every acquire/release/clear sequence was copied at each call site while
``SessionManager`` already held the per-session turn counters. This gate
rejects direct generation-flag writes and raw turn-counter calls in ``src/``
outside ``core/session/manager.py``; callers must use
``begin_generation_turn`` / ``finish_generation_turn`` /
``clear_generation_flags``. It also pins concurrent-turn behavior and proves
the scanner fails on the real pre-fix revisions.
"""

from __future__ import annotations

import ast
import pathlib
import subprocess

from core.session import SessionManager

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SRC_ROOT = _ROOT / "src"
_MANAGER = pathlib.Path("src/core/session/manager.py")
_FLAGS = {"is_generating_answer", "generation_cancel"}
_RAW_COUNTER_ATTRS = {
    "_acquire_generation_turn",
    "_release_generation_turn",
    "generation_turn_active",
    "_active_turn_counts",
}


def _is_session_manager(node: ast.AST) -> bool:
    return isinstance(node, ast.Name) and node.id == "SessionManager"


def _manager_call_violations(source: str) -> list[str]:
    problems: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not (isinstance(func, ast.Attribute) and _is_session_manager(func.value)):
            continue
        if func.attr in _RAW_COUNTER_ATTRS:
            problems.append(
                f"line {node.lineno}: raw generation-turn call {func.attr}()"
            )
            continue
        if func.attr != "set":
            continue
        flag_hits: list[str] = []
        for arg in node.args:
            if (
                isinstance(arg, ast.Constant)
                and isinstance(arg.value, str)
                and arg.value in _FLAGS
            ):
                flag_hits.append(arg.value)
        for keyword in node.keywords:
            if keyword.arg in _FLAGS:
                flag_hits.append(str(keyword.arg))
            elif (
                keyword.arg == "key"
                and isinstance(keyword.value, ast.Constant)
                and isinstance(keyword.value.value, str)
                and keyword.value.value in _FLAGS
            ):
                flag_hits.append(keyword.value.value)
        for flag in sorted(set(flag_hits)):
            problems.append(f"line {node.lineno}: direct SessionManager.set({flag!r})")
    return problems


def _raw_counter_attr_access_violations(source: str) -> list[str]:
    problems: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if (
            isinstance(node, ast.Attribute)
            and node.attr in _RAW_COUNTER_ATTRS
            and _is_session_manager(node.value)
        ):
            problems.append(
                f"line {node.lineno}: raw generation counter attr {node.attr}"
            )
    return problems


def _git_show(spec: str) -> str:
    return subprocess.check_output(
        ["git", "show", spec], cwd=_ROOT, text=True, encoding="utf-8"
    )


def test_generation_flags_have_one_write_owner() -> None:
    problems: list[str] = []
    owner = _MANAGER.as_posix()
    for path in sorted(_SRC_ROOT.rglob("*.py")):
        rel = path.relative_to(_ROOT).as_posix()
        if rel == owner:
            continue
        source = path.read_text(encoding="utf-8")
        for problem in _manager_call_violations(source):
            problems.append(f"{rel}: {problem}")
        for problem in _raw_counter_attr_access_violations(source):
            problems.append(f"{rel}: {problem}")
    assert not problems, (
        "Use SessionManager.begin_generation_turn/finish_generation_turn/"
        "clear_generation_flags; direct flag writes and raw turn counters "
        f"reopen the stale/concurrent clear class: {problems}"
    )


def test_finish_releases_only_and_clears_on_last_turn() -> None:
    sid = "gen-turn-gate-concurrent"
    SessionManager.reset_all_state(sid)
    SessionManager.set("generation_cancel", True, sid)
    SessionManager.begin_generation_turn(sid)
    SessionManager.begin_generation_turn(sid)
    assert SessionManager.get("is_generating_answer", False, sid) is True
    assert SessionManager.get("generation_cancel", False, sid) is True
    assert SessionManager.generation_turn_active(sid) is True

    SessionManager.finish_generation_turn(sid)
    assert SessionManager.get("is_generating_answer", False, sid) is True
    assert SessionManager.get("generation_cancel", False, sid) is True
    assert SessionManager.generation_turn_active(sid) is True

    SessionManager.finish_generation_turn(sid)
    assert SessionManager.get("is_generating_answer", False, sid) is False
    assert SessionManager.get("generation_cancel", False, sid) is False
    assert SessionManager.generation_turn_active(sid) is False


def test_begin_clear_cancel_flag_is_opt_in() -> None:
    sid = "gen-turn-gate-cancel-opt-in"
    SessionManager.reset_all_state(sid)
    SessionManager.set("generation_cancel", True, sid)
    SessionManager.begin_generation_turn(sid)
    assert SessionManager.get("generation_cancel", False, sid) is True
    SessionManager.finish_generation_turn(sid)
    SessionManager.set("generation_cancel", True, sid)
    SessionManager.begin_generation_turn(sid, clear_cancel=True)
    assert SessionManager.get("generation_cancel", False, sid) is False
    assert SessionManager.get("is_generating_answer", False, sid) is True
    SessionManager.finish_generation_turn(sid)
    assert SessionManager.get("is_generating_answer", False, sid) is False


def test_clear_flags_is_explicit_reset_and_finish_floors_at_zero() -> None:
    sid = "gen-turn-gate-reset"
    SessionManager.reset_all_state(sid)
    SessionManager.begin_generation_turn(sid, clear_cancel=True)
    SessionManager.set("generation_cancel", True, sid)
    SessionManager.clear_generation_flags(sid)
    assert SessionManager.get("is_generating_answer", False, sid) is False
    assert SessionManager.get("generation_cancel", False, sid) is False
    assert SessionManager.generation_turn_active(sid) is True

    SessionManager.finish_generation_turn(sid)
    SessionManager.finish_generation_turn(sid)
    assert SessionManager.get("is_generating_answer", False, sid) is False
    assert SessionManager.generation_turn_active(sid) is False


def test_reset_keeps_stale_turn_hold_until_it_finishes() -> None:
    sid = "gen-turn-gate-reset-all"
    SessionManager.reset_all_state(sid)
    SessionManager.begin_generation_turn(sid)
    assert SessionManager.generation_turn_active(sid) is True
    SessionManager.reset_all_state(sid)
    SessionManager.begin_generation_turn(sid)
    assert SessionManager.get("is_generating_answer", False, sid) is True
    # The stale turn's finisher must not idle the post-reset turn.
    SessionManager.finish_generation_turn(sid)
    assert SessionManager.get("is_generating_answer", False, sid) is True
    assert SessionManager.generation_turn_active(sid) is True
    SessionManager.finish_generation_turn(sid)
    assert SessionManager.get("is_generating_answer", False, sid) is False
    assert SessionManager.generation_turn_active(sid) is False


def test_gate_rejects_real_pre_fix_generation_flag_mistakes() -> None:
    old_rag = _git_show("fd18fa1^:src/core/rag_core.py")
    raw_rag = _git_show("fd18fa1:src/core/rag_core.py")
    old_streaming = _git_show("6bcce03^:src/ui/components/streaming.py")
    raw_streaming = _git_show("6bcce03:src/ui/components/streaming.py")
    old_chat = _git_show("bf4e5c1^:src/ui/components/chat.py")

    rag_problems = _manager_call_violations(old_rag)
    assert any(
        "SessionManager.set('is_generating_answer')" in problem
        for problem in rag_problems
    ), rag_problems
    raw_rag_problems = _manager_call_violations(raw_rag)
    assert any("_acquire_generation_turn" in problem for problem in raw_rag_problems), (
        raw_rag_problems
    )
    streaming_problems = _manager_call_violations(old_streaming)
    assert any(
        "SessionManager.set('is_generating_answer')" in problem
        for problem in streaming_problems
    ), streaming_problems
    raw_streaming_problems = _manager_call_violations(raw_streaming)
    assert any(
        "_release_generation_turn" in problem for problem in raw_streaming_problems
    ), raw_streaming_problems
    assert any(
        "raw generation counter attr _active_turn_counts" in problem
        for problem in _raw_counter_attr_access_violations(raw_streaming)
    ) or any("generation_turn_active" in problem for problem in raw_streaming_problems)
    assert any(
        "SessionManager.set('is_generating_answer')" in problem
        for problem in _manager_call_violations(old_chat)
    ), _manager_call_violations(old_chat)
