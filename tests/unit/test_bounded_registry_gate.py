"""Keep per-session in-memory registries bounded against unbounded growth.

Long-lived servers repeatedly accumulated session-keyed dicts without an
eviction cap: ``_PREWARM_SESSION_SEQ`` (``9718e70``),
``CircuitBreakerRegistry.session_breakers`` (``ce954b6``), and
``_BUILD_RERUN_LAST`` in ``src/main.py``. Each fix capped only the site that
was noticed.

This gate pins every known per-session registry's bounded eviction behavior
and rejects unguarded direct writes to ``_BUILD_RERUN_LAST`` outside
``_record_build_rerun_last``.
"""

from __future__ import annotations

import ast
import pathlib
import subprocess

from common.resilience import _SESSION_BREAKER_MAX, CircuitBreakerRegistry
from ui import bridge
from ui.components import reference_plan

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SRC_ROOT = _ROOT / "src"


def _direct_registry_writes(source: str, registry_name: str, owner_name: str) -> list[int]:
    """Return line numbers writing ``registry_name[...] = ...`` outside ``owner_name``."""
    tree = ast.parse(source)
    bad: list[int] = []

    def _visit(node: ast.AST, fn_name: str | None) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for child in ast.iter_child_nodes(node):
                _visit(child, node.name)
            return
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if (
                    isinstance(target, ast.Subscript)
                    and isinstance(target.value, ast.Name)
                    and target.value.id == registry_name
                    and fn_name != owner_name
                ):
                    bad.append(node.lineno)
        for child in ast.iter_child_nodes(node):
            _visit(child, fn_name)

    _visit(tree, None)
    return bad


def test_build_rerun_last_has_single_bounded_writer() -> None:
    source = (_SRC_ROOT / "main.py").read_text(encoding="utf-8")
    bad = _direct_registry_writes(
        source, "_BUILD_RERUN_LAST", "_record_build_rerun_last"
    )
    assert not bad, (
        f"direct _BUILD_RERUN_LAST writes outside _record_build_rerun_last at lines {bad}; "
        "route writes through _record_build_rerun_last so FIFO eviction runs"
    )


def test_build_rerun_last_evicts_oldest_past_cap() -> None:
    import main as main_module

    cap = main_module._BUILD_RERUN_LAST_CAP
    snapshot = dict(main_module._BUILD_RERUN_LAST)
    main_module._BUILD_RERUN_LAST.clear()
    try:
        for i in range(cap + 25):
            main_module._record_build_rerun_last(f"sess-{i}", float(i), "extracting")
        assert len(main_module._BUILD_RERUN_LAST) == cap
        assert "sess-0" not in main_module._BUILD_RERUN_LAST
        assert f"sess-{cap + 24}" in main_module._BUILD_RERUN_LAST
    finally:
        main_module._BUILD_RERUN_LAST.clear()
        main_module._BUILD_RERUN_LAST.update(snapshot)


def test_synced_sids_evicts_oldest_past_cap() -> None:
    cap = bridge._SYNCED_SID_CAP
    with bridge._last_synced_lock:
        snapshot = dict(bridge._synced_sids)
        bridge._synced_sids.clear()
        try:
            for i in range(cap + 10):
                bridge._mark_sid_synced(f"sid-{i}")
            assert len(bridge._synced_sids) == cap
            assert "sid-0" not in bridge._synced_sids
            assert f"sid-{cap + 9}" in bridge._synced_sids
        finally:
            bridge._synced_sids.clear()
            bridge._synced_sids.update(snapshot)


def test_session_breaker_registry_is_bounded() -> None:
    registry = CircuitBreakerRegistry()
    for i in range(_SESSION_BREAKER_MAX + 15):
        registry.get_breaker("llm", session_id=f"brk-{i}")
    assert len(registry.session_breakers) == _SESSION_BREAKER_MAX
    assert "brk-0" not in registry.session_breakers
    assert f"brk-{_SESSION_BREAKER_MAX + 14}" in registry.session_breakers


def test_prewarm_session_seq_is_bounded() -> None:
    cap = reference_plan._MAX_SESSION_SEQS
    with reference_plan._registry_lock:
        snapshot = dict(reference_plan._PREWARM_SESSION_SEQ)
        reference_plan._PREWARM_SESSION_SEQ.clear()
        try:
            for i in range(cap + 10):
                reference_plan._PREWARM_SESSION_SEQ[f"pre-{i}"] = i
            reference_plan._evict_if_needed_locked()
            assert len(reference_plan._PREWARM_SESSION_SEQ) == cap
            assert "pre-0" not in reference_plan._PREWARM_SESSION_SEQ
            assert f"pre-{cap + 9}" in reference_plan._PREWARM_SESSION_SEQ
        finally:
            reference_plan._PREWARM_SESSION_SEQ.clear()
            reference_plan._PREWARM_SESSION_SEQ.update(snapshot)


def test_gate_rejects_pre_fix_main_py() -> None:
    """Prove the AST check flags the real pre-fix direct writes at 9927dca."""
    old_main = subprocess.check_output(
        ["git", "show", "9927dca:src/main.py"], cwd=_ROOT, text=True, encoding="utf-8"
    )
    bad = _direct_registry_writes(
        old_main, "_BUILD_RERUN_LAST", "_record_build_rerun_last"
    )
    assert len(bad) >= 2, (
        f"expected pre-fix 9927dca:src/main.py to fail with >=2 direct writes, got {bad}"
    )
