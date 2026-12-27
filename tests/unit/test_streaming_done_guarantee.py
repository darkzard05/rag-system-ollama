"""P0 regression: bg_task must always terminate its queue with done.

Covers the three paths that previously bypassed run() finally:
- slot-wait interrupted by stop -> done (no hang)
- slot exhaustion -> error + done
- outer bg exception (loop failure) -> error + done
"""

import ast
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

import common.config as config
from common import stream_worker
from ui.components.streaming_core import stream_chunks


def _reset_stream_worker_state() -> None:
    with stream_worker._stream_lock:
        stream_worker._active_slots = 0
        stream_worker._waiting = 0
        stream_worker._active_streams.clear()
    with stream_worker._sem_lock:
        stream_worker._stream_sem = None
        stream_worker._last_limit = 0


def test_slot_exhaustion_emits_error_then_done(monkeypatch: Any) -> None:
    """Slot acquisition failure must surface error, not TimeoutError hang."""
    _reset_stream_worker_state()
    monkeypatch.setattr(config, "UI_STREAM_WORKERS", 2)
    import ui.components.streaming_core as sm

    monkeypatch.setattr(sm, "UI_STREAMING_SETUP_TIMEOUT", 5)
    monkeypatch.setattr(sm, "UI_STREAMING_TIMEOUT", 1)
    monkeypatch.setattr(sm, "UI_STREAMING_HARD_TIMEOUT", 0)
    monkeypatch.setattr(sm, "acquire_stream_slot", lambda *a, **k: False)
    # Fast-forward the 30s slot deadline so bg_task emits error+done
    # before the consumer's 3-strike timeout.
    calls = {"n": 0}

    def _fast_perf() -> float:
        calls["n"] += 1
        return 0.0 if calls["n"] <= 3 else 31.0

    monkeypatch.setattr(sm.time, "perf_counter", _fast_perf)

    with pytest.raises(RuntimeError, match="동시 스트림"):
        list(stream_chunks("q", "m", "slot-done-sess"))
    _reset_stream_worker_state()


def test_outer_bg_exception_surfaces_error_not_hang(monkeypatch: Any) -> None:
    """Worker submission failure must send error+done instead of 3x Empty hang."""
    _reset_stream_worker_state()
    import ui.components.streaming_core as sm

    monkeypatch.setattr(sm, "UI_STREAMING_SETUP_TIMEOUT", 5)
    monkeypatch.setattr(sm, "UI_STREAMING_TIMEOUT", 1)
    monkeypatch.setattr(sm, "UI_STREAMING_HARD_TIMEOUT", 0)

    boom = RuntimeError("worker boom")

    class _BoomWorker:
        @property
        def loop(self) -> Any:
            return None

        def submit(self, coro: Any) -> Any:
            coro.close()
            raise boom

    monkeypatch.setattr(sm, "AsyncWorker", _BoomWorker)

    with pytest.raises(RuntimeError) as exc_info:
        list(stream_chunks("q", "m", "outer-err-sess"))
    assert exc_info.value is boom
    _reset_stream_worker_state()


def test_done_sent_exactly_once_on_success(monkeypatch: Any) -> None:
    """Normal path terminates with EXACTLY ONE done through the real queue.

    The old harness scripted ``Queue.get`` with fabricated items, so the
    consumer never drained the real queue, and the assertion (``<= 2``)
    accepted the duplicate it claimed to forbid. This version drives the
    real producer path: the mocked handler yields one chunk, the runner's
    ``finally`` emits the single done via the ``_done_once`` guard, and the
    consumer drains it. Dropping the guard emits done twice -> fails.
    """
    _reset_stream_worker_state()
    import queue as _q

    import ui.components.streaming_core as sm

    monkeypatch.setattr(sm, "UI_STREAMING_SETUP_TIMEOUT", 5)
    monkeypatch.setattr(sm, "UI_STREAMING_TIMEOUT", 5)
    monkeypatch.setattr(sm, "UI_STREAMING_HARD_TIMEOUT", 0)

    puts: list[Any] = []
    real_put = _q.Queue.put

    def _spy_put(self: Any, item: Any, *a: Any, **k: Any) -> Any:
        puts.append(item)
        return real_put(self, item, *a, **k)

    monkeypatch.setattr(_q.Queue, "put", _spy_put)

    async def _ready_astream(*a: Any, **kw: Any) -> Any:
        return object()

    async def _one_chunk_stream(_gen: Any, **kw: Any) -> Any:
        yield MagicMock()

    mock_handler = MagicMock()
    mock_handler.stream_graph_events.side_effect = lambda gen, **kw: _one_chunk_stream(
        gen
    )

    with (
        patch("core.rag_core.RAGSystem.astream", side_effect=_ready_astream),
        patch(
            "ui.components.streaming_core.get_streaming_handler",
            return_value=mock_handler,
        ),
    ):
        result = list(stream_chunks("q", "m", "done-once-sess"))

    assert len(result) == 1, "the single chunk must flow through the real queue"
    tuples = [item for item in puts if isinstance(item, tuple) and len(item) == 2]
    done_count = sum(1 for kind, _ in tuples if kind == "done")
    assert done_count == 1, (
        f"done must be emitted exactly once per turn (_done_once guard): {done_count}"
    )
    assert not any(kind == "error" for kind, _ in tuples)
    _reset_stream_worker_state()


def _find_stream_runner(tree: ast.AST) -> ast.FunctionDef | ast.AsyncFunctionDef:
    """Locate the stream runner: the function that both awaits run() and
    releases the slot. Name-agnostic on purpose — the historical shape was
    ``bg_task`` (pre-6f679e8) and a rename must not silently disable the
    no-hang contract check below.
    """
    candidates = [
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and any(
            isinstance(n, ast.Call)
            and (
                (isinstance(n.func, ast.Name) and n.func.id == "run")
                or (isinstance(n.func, ast.Attribute) and n.func.attr == "run")
            )
            for n in ast.walk(node)
        )
        and any(
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id == "release_stream_slot"
            for n in ast.walk(node)
        )
    ]
    # Keep the innermost candidate: the outer stream_chunks nests the runner,
    # and ast.walk on the outer function sees the inner calls too.
    innermost = [
        cand
        for cand in candidates
        if not any(
            other is not cand and any(node is other for node in ast.walk(cand))
            for other in candidates
        )
    ]
    assert len(innermost) == 1, (
        f"expected exactly one stream runner (run() + release_stream_slot), "
        f"found {[getattr(c, 'name', '?') for c in innermost]}"
    )
    return innermost[0]


def test_every_runner_exit_path_emits_done_via_finally() -> None:
    """Hang-prevention contract: every runner return funnels through a
    finally that emits done, and done is only put by the _emit_done owner.

    Substring presence checks (``"finally:" in body``) passed even when an
    early return bypassed the done emission — the exact 05886c1 hang shape
    (slot-wait stop returned without done). This AST check fails on the
    real pre-fix source: bg_task at 05886c1^ has uncovered returns and a
    bare ``q.put(("done", None))`` on the slot-exhaustion path.
    """
    src_path = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "ui"
        / "components"
        / "streaming_core.py"
    )
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    runner = _find_stream_runner(tree)

    def _emits_done_in_finally(try_node: ast.Try) -> bool:
        return any(
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id == "_emit_done"
            for stmt in try_node.finalbody
            for n in ast.walk(stmt)
        )

    covered: set[int] = set()
    for try_node in (n for n in ast.walk(runner) if isinstance(n, ast.Try)):
        if not _emits_done_in_finally(try_node):
            continue
        branches: list[list[ast.stmt]] = [try_node.body, try_node.orelse]
        branches.extend(handler.body for handler in try_node.handlers)
        for branch in branches:
            for stmt in branch:
                for n in ast.walk(stmt):
                    covered.add(id(n))

    uncovered_returns = [
        node
        for node in ast.walk(runner)
        if isinstance(node, ast.Return) and id(node) not in covered
    ]
    assert not uncovered_returns, (
        f"{runner.name}: {len(uncovered_returns)} return path(s) bypass the "
        "done-emitting finally (silent hang regression)"
    )

    bare_done_puts = [
        node
        for node in ast.walk(runner)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "put"
        and node.args
        and isinstance(node.args[0], ast.Tuple)
        and any(
            isinstance(el, ast.Constant) and el.value == "done"
            for el in node.args[0].elts
        )
    ]
    assert not bare_done_puts, (
        f"{runner.name}: done must be emitted only through the _emit_done "
        "owner (single-writer), not by a bare q.put"
    )
