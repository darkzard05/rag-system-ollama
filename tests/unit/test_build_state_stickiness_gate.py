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
  empty-slot guard, and the per-build token guard as live aborting conditions
  before the build_state store, so a stale snapshot cannot replace the stored
  outcome or resurrect a cleared one.
- ``SessionManager.update_build_state`` rejects a token-stamped event from a
  replaced worker in a live aborting guard before applying it, and the
  production caller in ``main.py`` passes its worker token.
- Both session resets bump the session generation with a live call, and the
  model-swap worker checks that generation before writing.

Comments and constant-false branches never satisfy these checks: every guard
is matched on the AST of live code.
"""

from __future__ import annotations

import ast
import inspect
import pathlib
import subprocess
import textwrap

from core.session import SessionManager

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SRC_ROOT = _ROOT / "src"
_OWNER = "core/build_state.py"
_MUTATED_FIELDS = ("phase", "finished_at")

_FuncNode = ast.FunctionDef | ast.AsyncFunctionDef


def _git_show(spec: str) -> str:
    return subprocess.check_output(
        ["git", "show", spec], cwd=_ROOT, text=True, encoding="utf-8"
    )


def _is_dead_test(test: ast.expr) -> bool:
    return isinstance(test, ast.Constant) and not test.value


def _walk_live(node: ast.AST) -> list[ast.AST]:
    """Walk ``node`` skipping constant-false branches and nested functions."""
    result: list[ast.AST] = []

    def visit(current: ast.AST) -> None:
        if current is not node and isinstance(
            current, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)
        ):
            return
        if isinstance(current, ast.If) and _is_dead_test(current.test):
            for child in current.orelse:
                visit(child)
            return
        if isinstance(current, ast.While) and _is_dead_test(current.test):
            for child in current.orelse:
                visit(child)
            return
        result.append(current)
        for child in ast.iter_child_nodes(current):
            visit(child)

    visit(node)
    return result


def _function_node(source: str, name: str) -> _FuncNode | None:
    """Return the first function/method named ``name`` in ``source``."""
    try:
        tree = ast.parse(textwrap.dedent(source))
    except SyntaxError:
        return None
    for node in ast.walk(tree):
        if (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == name
        ):
            return node
    return None


def _call_name(call: ast.Call) -> str:
    func = call.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


def _expr_walk(node: ast.AST, negated: bool = False):
    """Yield ``(node, under_not)`` for expression nodes, tracking ``not``."""
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        yield from _expr_walk(node.operand, not negated)
        return
    yield node, negated
    if isinstance(node, ast.BoolOp):
        for value in node.values:
            yield from _expr_walk(value, negated)
    elif isinstance(node, ast.UnaryOp):
        yield from _expr_walk(node.operand, negated)
    elif isinstance(node, ast.BinOp):
        yield from _expr_walk(node.left, negated)
        yield from _expr_walk(node.right, negated)
    elif isinstance(node, ast.Compare):
        yield from _expr_walk(node.left, negated)
        for comparator in node.comparators:
            yield from _expr_walk(comparator, negated)
    elif isinstance(node, ast.Call):
        yield from _expr_walk(node.func, negated)
        for arg in node.args:
            yield from _expr_walk(arg, negated)
        for keyword in node.keywords:
            yield from _expr_walk(keyword.value, negated)
    elif isinstance(node, ast.Attribute):
        yield from _expr_walk(node.value, negated)
    elif isinstance(node, ast.Subscript):
        yield from _expr_walk(node.value, negated)
        yield from _expr_walk(node.slice, negated)
    elif isinstance(node, ast.IfExp):
        yield from _expr_walk(node.test, negated)
        yield from _expr_walk(node.body, negated)
        yield from _expr_walk(node.orelse, negated)


def _is_aborting_if(node: ast.If) -> bool:
    return any(
        isinstance(sub, (ast.Return, ast.Raise))
        for stmt in node.body
        for sub in _walk_live(stmt)
    )


def _aborting_guards(func: ast.AST) -> list[tuple[ast.If, ast.expr]]:
    return [
        (node, node.test)
        for node in _walk_live(func)
        if isinstance(node, ast.If) and _is_aborting_if(node)
    ]


def _positive_call(test: ast.expr, name: str) -> bool:
    return any(
        not negated
        and isinstance(node, ast.Call)
        and (
            (isinstance(node.func, ast.Name) and node.func.id == name)
            or (isinstance(node.func, ast.Attribute) and node.func.attr == name)
        )
        for node, negated in _expr_walk(test)
    )


def _is_terminal_current_phase(test: ast.expr) -> bool:
    return any(
        not negated
        and isinstance(node, ast.Call)
        and (
            (isinstance(node.func, ast.Name) and node.func.id == "is_terminal")
            or (
                isinstance(node.func, ast.Attribute) and node.func.attr == "is_terminal"
            )
        )
        and len(node.args) == 1
        and ast.unparse(node.args[0]) == "current.phase"
        for node, negated in _expr_walk(test)
    )


def _none_is_current(test: ast.expr) -> bool:
    for node, negated in _expr_walk(test):
        if negated or not isinstance(node, ast.Compare):
            continue
        if len(node.ops) != 1 or not isinstance(node.ops[0], ast.Is):
            continue
        sides = [node.left, *node.comparators]
        has_current = any(
            isinstance(side, ast.Name) and side.id == "current" for side in sides
        )
        has_none = any(
            isinstance(side, ast.Constant) and side.value is None for side in sides
        )
        if has_current and has_none:
            return True
    return False


def _positive_compare_parts(
    test: ast.expr, op_type: type[ast.cmpop]
) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for node, negated in _expr_walk(test):
        if negated or not isinstance(node, ast.Compare):
            continue
        if len(node.ops) != 1 or not isinstance(node.ops[0], op_type):
            continue
        left = ast.unparse(node.left)
        right = ast.unparse(node.comparators[0])
        pairs.append((left, right))
    return pairs


def _has_identity_compare(
    test: ast.expr, op_type: type[ast.cmpop], left: str, right: str
) -> bool:
    return any(
        {a, b} == {left, right} for a, b in _positive_compare_parts(test, op_type)
    )


def _build_state_store_lines(func: ast.AST) -> list[int]:
    lines: list[int] = []
    for node in _walk_live(func):
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
        else:
            continue
        for target in targets:
            if (
                isinstance(target, ast.Subscript)
                and isinstance(target.slice, ast.Constant)
                and target.slice.value == "build_state"
            ):
                lines.append(node.lineno)
    return sorted(set(lines))


def _finalize_has_sticky_guard(source: str) -> bool:
    """A finalize that stores unconditionally can clobber a newer outcome."""
    func = _function_node(source, "finalize_build_state")
    if func is None:
        return False
    stores = _build_state_store_lines(func)
    if not stores:
        return False
    store_line = min(stores)
    return any(
        if_node.lineno < store_line and _is_terminal_current_phase(test)
        for if_node, test in _aborting_guards(func)
    )


def _finalize_has_empty_slot_guard(source: str) -> bool:
    """A finalize after reset must not resurrect the cleared build slot."""
    func = _function_node(source, "finalize_build_state")
    if func is None:
        return False
    stores = _build_state_store_lines(func)
    if not stores:
        return False
    store_line = min(stores)
    return any(
        if_node.lineno < store_line and _none_is_current(test)
        for if_node, test in _aborting_guards(func)
    )


def _finalize_has_token_guard(source: str) -> bool:
    """Identity-tied stale snapshots are rejected by the per-build token."""
    func = _function_node(source, "finalize_build_state")
    if func is None:
        return False
    stores = _build_state_store_lines(func)
    if not stores:
        return False
    store_line = min(stores)
    return any(
        if_node.lineno < store_line
        and _has_identity_compare(
            test, ast.NotEq, "build.build_token", "current.build_token"
        )
        for if_node, test in _aborting_guards(func)
    )


def _update_has_token_guard(source: str) -> bool:
    """Progress events from a replaced worker must be rejected pre-apply."""
    func = _function_node(source, "update_build_state")
    if func is None:
        return False
    applies = [
        node
        for node in _walk_live(func)
        if isinstance(node, ast.Call) and _call_name(node) == "apply_event"
    ]
    if not applies:
        return False
    apply_line = min(node.lineno for node in applies)
    for if_node, test in _aborting_guards(func):
        if if_node.lineno >= apply_line:
            continue
        has_not_none = _has_identity_compare(test, ast.IsNot, "build_token", "None")
        has_mismatch = _has_identity_compare(
            test, ast.NotEq, "build.build_token", "build_token"
        )
        if has_not_none and has_mismatch:
            return True
    return False


def _reset_bumps_generation(source: str, name: str) -> bool:
    func = _function_node(source, name)
    if func is None:
        return False
    return any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "_bump_session_generation"
        for node in _walk_live(func)
    )


def _report_event_passes_token(source: str) -> bool:
    func = _function_node(source, "_report_event")
    if func is None:
        return False
    return any(
        isinstance(node, ast.Call)
        and _call_name(node) == "update_build_state"
        and any(
            keyword.arg == "build_token"
            and isinstance(keyword.value, ast.Name)
            and keyword.value.id == "worker_build_token"
            for keyword in node.keywords
        )
        for node in _walk_live(func)
    )


def _is_current_generation_guard(source: str) -> bool:
    func = _function_node(source, "_is_current_generation")
    if func is None:
        return False
    for node in _walk_live(func):
        if not isinstance(node, ast.Return) or not isinstance(node.value, ast.Compare):
            continue
        compare = node.value
        if len(compare.ops) != 1 or not isinstance(compare.ops[0], ast.Eq):
            continue
        sides = {
            ast.unparse(compare.left),
            ast.unparse(compare.comparators[0]),
        }
        if sides == {
            "SessionManager.get_session_generation(session_id)",
            "expected_generation",
        }:
            return True
    return False


def _is_build_state_owner(rel_path: pathlib.Path) -> bool:
    return rel_path.as_posix().endswith(_OWNER)


def _is_mutated_field_name(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and node.value in _MUTATED_FIELDS
    )


def _is_dict_storage(node: ast.AST) -> bool:
    if isinstance(node, ast.Attribute) and node.attr == "__dict__":
        return True
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "vars"
    )


def _is_field_target(target: ast.AST) -> bool:
    if isinstance(target, ast.Attribute):
        return target.attr in _MUTATED_FIELDS
    if isinstance(target, ast.Subscript):
        return _is_dict_storage(target.value) and _is_mutated_field_name(target.slice)
    return False


def _direct_mutations(source: str) -> list[str]:
    """Return direct ``phase`` / ``finished_at`` writes outside the SSoT."""
    tree = ast.parse(source)
    problems: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
            targets = [node.target]
        elif isinstance(node, ast.Delete):
            targets = node.targets
        else:
            targets = []
        for target in targets:
            if _is_field_target(target):
                problems.append(
                    f"{ast.unparse(target)} = ... (line {getattr(node, 'lineno', '?')})"
                )
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if (
            isinstance(func, ast.Name)
            and func.id in {"setattr", "delattr"}
            and len(node.args) >= 2
            and _is_mutated_field_name(node.args[1])
        ):
            problems.append(
                f"{func.id}(..., {node.args[1].value!r}, ...) (line {node.lineno})"
            )
        if (
            isinstance(func, ast.Attribute)
            and func.attr == "update"
            and _is_dict_storage(func.value)
        ):
            keys: set[str] = set()
            for arg in node.args:
                if isinstance(arg, ast.Dict):
                    keys.update(
                        key.value
                        for key in arg.keys
                        if isinstance(key, ast.Constant) and isinstance(key.value, str)
                    )
            keys.update(kw.arg for kw in node.keywords if kw.arg)
            hits = sorted(keys & set(_MUTATED_FIELDS))
            if hits:
                problems.append(
                    f"{ast.unparse(func.value)}.update({hits}) (line {node.lineno})"
                )
    return problems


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
    assert _report_event_passes_token(source), (
        "main._report_event must pass the worker's build_token to "
        "update_build_state (1b3a078)"
    )
    assert _is_current_generation_guard(source), (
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


def test_gate_rejects_comments_dead_branches_and_setattr_writes() -> None:
    """Comments, constant-false branches, and setattr/dict writes cannot pass."""
    commented_finalize = textwrap.dedent(
        """
        def finalize_build_state(cls, build, session_id=None):
            current = st.get("build_state")
            # if current is None: return copy.copy(build)
            # if is_terminal(current.phase): return copy.copy(current)
            # if build.build_token != current.build_token: return copy.copy(current)
            st["build_state"] = stored
        """
    )
    assert not _finalize_has_sticky_guard(commented_finalize)
    assert not _finalize_has_empty_slot_guard(commented_finalize)
    assert not _finalize_has_token_guard(commented_finalize)

    dead_branch_finalize = textwrap.dedent(
        """
        def finalize_build_state(cls, build, session_id=None):
            current = st.get("build_state")
            if False:
                if current is None:
                    return copy.copy(build)
                if is_terminal(current.phase):
                    return copy.copy(current)
                if build.build_token != current.build_token:
                    return copy.copy(current)
            st["build_state"] = stored
        """
    )
    assert not _finalize_has_sticky_guard(dead_branch_finalize)
    assert not _finalize_has_empty_slot_guard(dead_branch_finalize)
    assert not _finalize_has_token_guard(dead_branch_finalize)

    non_aborting_finalize = textwrap.dedent(
        """
        def finalize_build_state(cls, build, session_id=None):
            current = st.get("build_state")
            if is_terminal(current.phase):
                logger.warning("terminal")
            if build.build_token != current.build_token:
                logger.warning("stale")
            st["build_state"] = stored
        """
    )
    assert not _finalize_has_sticky_guard(non_aborting_finalize)
    assert not _finalize_has_token_guard(non_aborting_finalize)

    guard_after_store = textwrap.dedent(
        """
        def finalize_build_state(cls, build, session_id=None):
            current = st.get("build_state")
            st["build_state"] = stored
            if current is None:
                return copy.copy(build)
            if is_terminal(current.phase):
                return copy.copy(current)
            if build.build_token != current.build_token:
                return copy.copy(current)
        """
    )
    assert not _finalize_has_sticky_guard(guard_after_store)
    assert not _finalize_has_empty_slot_guard(guard_after_store)
    assert not _finalize_has_token_guard(guard_after_store)

    inverted_update = textwrap.dedent(
        """
        def update_build_state(cls, event, session_id=None, build_token=None):
            if not (
                build_token is not None and build.build_token != build_token
            ):
                return None
            apply_event(build, event)
        """
    )
    assert not _update_has_token_guard(inverted_update)

    commented_update = textwrap.dedent(
        """
        def update_build_state(cls, event, session_id=None, build_token=None):
            # if build_token is not None and build.build_token != build_token: return None
            apply_event(build, event)
        """
    )
    assert not _update_has_token_guard(commented_update)

    commented_reset = textwrap.dedent(
        """
        def reset_conversation(cls, session_id=None):
            # cls._bump_session_generation(sid)
            state["messages"] = []
        """
    )
    assert not _reset_bumps_generation(commented_reset, "reset_conversation")

    dead_reset = textwrap.dedent(
        """
        def reset_all_state(cls, session_id=None):
            if False:
                cls._bump_session_generation(sid)
            cls.init_session(sid)
        """
    )
    assert not _reset_bumps_generation(dead_reset, "reset_all_state")

    direct_writes = [
        "build.phase = BuildPhase.DONE",
        "build.finished_at = time.time()",
        'setattr(build, "phase", BuildPhase.DONE)',
        'delattr(build, "finished_at")',
        'build.__dict__["phase"] = BuildPhase.DONE',
        'vars(build)["finished_at"] = 1.0',
        'build.__dict__.update({"phase": BuildPhase.DONE})',
        "vars(build).update(finished_at=1.0)",
        "del build.phase",
    ]
    for snippet in direct_writes:
        assert _direct_mutations(snippet), f"missed direct write: {snippet}"

    safe_reads = [
        "phase = build.phase",
        "state.other = 1",
        'setattr(build, "pct", 50)',
        'build.__dict__.update({"pct": 50})',
    ]
    for snippet in safe_reads:
        assert _direct_mutations(snippet) == [], f"false positive: {snippet}"

    commented_report = textwrap.dedent(
        """
        def _report_event(event):
            # build_token=worker_build_token
            SessionManager.update_build_state(event, session_id=session_id)
        """
    )
    assert not _report_event_passes_token(commented_report)

    dead_report = textwrap.dedent(
        """
        def _report_event(event):
            if False:
                SessionManager.update_build_state(
                    event, build_token=worker_build_token
                )
            SessionManager.update_build_state(event, session_id=session_id)
        """
    )
    assert not _report_event_passes_token(dead_report)

    commented_gen = textwrap.dedent(
        """
        def _is_current_generation():
            # return SessionManager.get_session_generation(session_id) == expected_generation
            return True
        """
    )
    assert not _is_current_generation_guard(commented_gen)


def test_gate_rejects_real_pre_fix_commit_snapshots() -> None:
    """Prove the AST checks fail on real pre-fix history checkpoints."""
    assert not _finalize_has_sticky_guard(
        _git_show("7f8f986^:src/core/session/manager.py")
    ), "pre-7f8f986 finalize passed the sticky guard"
    assert not _finalize_has_empty_slot_guard(
        _git_show("5a84d45^:src/core/session/manager.py")
    ), "pre-5a84d45 finalize passed the empty-slot guard"
    assert not _finalize_has_token_guard(
        _git_show("14effe8^:src/core/session/manager.py")
    ), "pre-14effe8 finalize passed the token guard"
    pre_1b3a078_manager = _git_show("1b3a078^:src/core/session/manager.py")
    assert not _update_has_token_guard(pre_1b3a078_manager), (
        "pre-1b3a078 update passed the token guard"
    )
    assert not _report_event_passes_token(_git_show("1b3a078^:src/main.py")), (
        "pre-1b3a078 _report_event passed the token check"
    )
    pre_d2e92f3_manager = _git_show("d2e92f3^:src/core/session/manager.py")
    assert not _reset_bumps_generation(pre_d2e92f3_manager, "reset_all_state"), (
        "pre-d2e92f3 reset_all_state passed the generation bump check"
    )
    assert not _reset_bumps_generation(pre_d2e92f3_manager, "reset_conversation"), (
        "pre-d2e92f3 reset_conversation passed the generation bump check"
    )
    assert not _is_current_generation_guard(_git_show("d2e92f3^:src/main.py")), (
        "pre-d2e92f3 main passed the generation guard check"
    )
