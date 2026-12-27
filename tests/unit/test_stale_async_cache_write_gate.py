"""Stale in-flight cache completions must not resurrect a cleared entry.

The same stale-write class recurred in two independent cache owners:

- ``704c86a``: ``MemoizingEmbedding._compute`` stored the computed vector
  unconditionally, so ``clear()`` during an in-flight compute was undone by
  the late completion. ``0c1f7b6`` then preserved takeover late-completions
  (a successor's registration is still cache-valid) while skipping cleared
  ones.
- ``72f2eb7``: ``_bg_fetch_models_task`` fetched the Ollama model list and
  stored it without a generation check, so ``clear_available_models_cache()``
  during the fetch was resurrected by the late completion.

Both fixes shipped without a gate that would fail if the guard were dropped.
This module pins the guards in source, exercises the real clear-mid-flight
behavior, and proves the detectors reject the real pre-fix revisions
(``704c86a^`` and ``72f2eb7^``). It runs locally and in CI through
``pytest tests/unit``.
"""

from __future__ import annotations

import ast
import pathlib
import subprocess
import threading
import time
from collections.abc import Callable

from langchain_core.embeddings import Embeddings

import core._loaders as loaders
from core.embedding_memo import MemoizingEmbedding

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SRC_ROOT = _ROOT / "src"
_MODEL_LOADER = _SRC_ROOT / "core" / "model_loader.py"
_LOADERS = _SRC_ROOT / "core" / "_loaders.py"


def _git_show(spec: str) -> str:
    return subprocess.check_output(
        ["git", "show", spec], cwd=_ROOT, text=True, encoding="utf-8"
    )


def _find_class(tree: ast.AST, name: str) -> ast.ClassDef | None:
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == name:
            return node
    return None


def _find_function(
    tree: ast.AST, name: str
) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
    for node in ast.walk(tree):
        if (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == name
        ):
            return node
    return None


def _mentions_in_flight_get(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if (
            isinstance(sub, ast.Call)
            and isinstance(sub.func, ast.Attribute)
            and sub.func.attr == "get"
            and isinstance(sub.func.value, ast.Attribute)
            and sub.func.value.attr == "_in_flight"
        ):
            return True
    return False


def _parents(fn: ast.AST) -> dict[ast.AST, ast.AST]:
    parents: dict[ast.AST, ast.AST] = {}
    for node in ast.walk(fn):
        for child in ast.iter_child_nodes(node):
            parents[child] = node
    return parents


def _memo_store_guard_problems(source: str) -> list[str]:
    """Reject a ``_store_locked`` call that is not guarded by ``_in_flight``."""
    tree = ast.parse(source)
    cls = _find_class(tree, "MemoizingEmbedding")
    if cls is None:
        return ["MemoizingEmbedding missing"]
    fn = next(
        (
            node
            for node in cls.body
            if isinstance(node, ast.FunctionDef) and node.name == "_compute"
        ),
        None,
    )
    if fn is None:
        return ["MemoizingEmbedding._compute missing"]

    stores = [
        node
        for node in ast.walk(fn)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "_store_locked"
    ]
    if not stores:
        return ["_compute no longer stores computed vectors"]

    guard_vars: set[str] = set()
    for node in ast.walk(fn):
        if isinstance(node, ast.Assign) and _mentions_in_flight_get(node.value):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    guard_vars.add(target.id)

    parents = _parents(fn)
    problems: list[str] = []
    for store in stores:
        cur = parents.get(store)
        guarded = False
        while cur is not None and cur is not fn:
            if isinstance(cur, ast.If):
                if _mentions_in_flight_get(cur.test):
                    guarded = True
                    break
                test_names = {
                    sub.id for sub in ast.walk(cur.test) if isinstance(sub, ast.Name)
                }
                if test_names & guard_vars:
                    guarded = True
                    break
            cur = parents.get(cur)
        if not guarded:
            problems.append(
                f"line {store.lineno}: _store_locked is not guarded by the "
                "_in_flight registration check (clear() would be resurrected)"
            )
    return problems


def _is_lock_with(node: ast.With, lock_name: str) -> bool:
    return any(
        isinstance(item.context_expr, ast.Name) and item.context_expr.id == lock_name
        for item in node.items
    )


def _is_generation_guard(test: ast.AST, gen_vars: set[str]) -> bool:
    for node in ast.walk(test):
        if not isinstance(node, ast.Compare):
            continue
        names = {sub.id for sub in ast.walk(node) if isinstance(sub, ast.Name)}
        attrs = {sub.attr for sub in ast.walk(node) if isinstance(sub, ast.Attribute)}
        if "_models_cache_generation" in names | attrs and names & gen_vars:
            return True
    return False


def _models_fetch_guard_problems(source: str) -> list[str]:
    """Reject a background models fetch that lacks a clear-generation guard."""
    tree = ast.parse(source)
    problems: list[str] = []
    fetch_fn = _find_function(tree, "_bg_fetch_models_task")
    if fetch_fn is None:
        return ["_bg_fetch_models_task missing"]

    gen_vars: set[str] = set()
    snapshot_lines: list[int] = []
    fetch_lines: list[int] = []
    for node in ast.walk(fetch_fn):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "_fetch_available_models"
        ):
            fetch_lines.append(node.lineno)
        value: ast.AST | None = None
        targets: list[ast.AST] = []
        if isinstance(node, ast.Assign):
            value = node.value
            targets = list(node.targets)
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            value = node.value
            targets = [node.target]
        if value is not None and any(
            isinstance(sub, ast.Name) and sub.id == "_models_cache_generation"
            for sub in ast.walk(value)
        ):
            snapshot_lines.append(node.lineno)
            for target in targets:
                if isinstance(target, ast.Name):
                    gen_vars.add(target.id)

    if not snapshot_lines or not fetch_lines:
        problems.append(
            "_bg_fetch_models_task must snapshot _models_cache_generation "
            "before calling _fetch_available_models()"
        )
    elif min(snapshot_lines) > min(fetch_lines):
        problems.append(
            "_bg_fetch_models_task reads _models_cache_generation after the fetch"
        )

    parents = _parents(fetch_fn)
    stores = [
        node
        for node in ast.walk(fetch_fn)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(t, ast.Name) and t.id == "_models_cache" for t in node.targets
        )
    ]
    if not stores:
        problems.append("_bg_fetch_models_task no longer stores the model list")
    for store in stores:
        cur = parents.get(store)
        seen_guard = False
        seen_lock = False
        guard_outside_lock = False
        while cur is not None and cur is not fetch_fn:
            if isinstance(cur, ast.If) and _is_generation_guard(cur.test, gen_vars):
                seen_guard = True
            if isinstance(cur, ast.With) and _is_lock_with(cur, "_models_cache_lock"):
                if not seen_guard:
                    guard_outside_lock = True
                seen_lock = True
                break
            cur = parents.get(cur)
        if not seen_guard:
            problems.append(
                f"line {store.lineno}: background store lacks a generation "
                "guard (a mid-fetch clear would be resurrected)"
            )
        elif not seen_lock:
            problems.append(
                f"line {store.lineno}: background store is not under _models_cache_lock"
            )
        elif guard_outside_lock:
            problems.append(
                f"line {store.lineno}: generation guard must be inside "
                "_models_cache_lock"
            )

    clear_fn = _find_function(tree, "clear_available_models_cache")
    if clear_fn is None:
        problems.append("clear_available_models_cache missing")
        return problems

    globals_declared = {
        name
        for node in ast.walk(clear_fn)
        if isinstance(node, ast.Global)
        for name in node.names
    }
    if "_models_cache_generation" not in globals_declared:
        problems.append(
            "clear_available_models_cache does not declare the generation global"
        )

    bumps = [
        node
        for node in ast.walk(clear_fn)
        if isinstance(node, ast.AugAssign)
        and isinstance(node.target, ast.Name)
        and node.target.id == "_models_cache_generation"
    ]
    if not bumps:
        problems.append("clear_available_models_cache does not bump the generation")

    clear_locks = [
        node
        for node in ast.walk(clear_fn)
        if isinstance(node, ast.With) and _is_lock_with(node, "_models_cache_lock")
    ]
    mutation_nodes = [
        node
        for node in ast.walk(clear_fn)
        if isinstance(node, (ast.Assign, ast.AugAssign))
        and any(
            isinstance(t, ast.Name)
            and t.id in {"_models_cache", "_models_cache_generation"}
            for t in (node.targets if isinstance(node, ast.Assign) else [node.target])
        )
    ]
    for mutation in mutation_nodes:
        if not any(
            mutation in set(ast.walk(lock)) or mutation is lock for lock in clear_locks
        ):
            problems.append(
                "clear_available_models_cache mutates cache state outside "
                "_models_cache_lock"
            )
    return problems


def test_memo_compute_store_is_guarded_against_clear() -> None:
    problems = _memo_store_guard_problems(_MODEL_LOADER.read_text(encoding="utf-8"))
    assert not problems, (
        "MemoizingEmbedding._compute must only store while the registration "
        f"is still valid (and take over successors without popping): {problems}"
    )


def test_models_bg_fetch_is_generation_guarded() -> None:
    problems = _models_fetch_guard_problems(_LOADERS.read_text(encoding="utf-8"))
    assert not problems, (
        "Background models fetch must snapshot _models_cache_generation, "
        "recheck it under _models_cache_lock before storing, and "
        f"clear_available_models_cache must bump it under the lock: {problems}"
    )


def test_gate_rejects_real_pre_fix_stale_writes() -> None:
    old_memo = _git_show("704c86a^:src/core/model_loader.py")
    old_loaders = _git_show("72f2eb7^:src/core/_loaders.py")
    assert any(
        "_store_locked" in problem for problem in _memo_store_guard_problems(old_memo)
    ), "expected 704c86a^ unconditional _store_locked to be rejected"
    assert any(
        "generation" in problem for problem in _models_fetch_guard_problems(old_loaders)
    ), "expected 72f2eb7^ unguarded background store to be rejected"


class _GatedEmbeddings(Embeddings):
    def __init__(self) -> None:
        self.started = threading.Event()
        self.release = threading.Event()
        self.calls = 0

    def embed_query(self, text: str) -> list[float]:
        self.calls += 1
        call = self.calls
        self.started.set()
        self.release.wait(5.0)
        return [float(call)]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.0]] * len(texts)


def _wait_until(predicate: Callable[[], bool], timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("condition wait timed out")
        time.sleep(0.01)


def test_clear_mid_compute_does_not_resurrect_memo_entry() -> None:
    inner = _GatedEmbeddings()
    memo = MemoizingEmbedding(inner)
    results: list[list[float]] = []

    def run() -> None:
        results.append(memo.embed_query("q"))

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    assert inner.started.wait(5.0) is True

    memo.clear()
    inner.release.set()
    thread.join(timeout=5.0)
    assert not thread.is_alive()
    assert results == [[1.0]]
    assert "q" not in memo._cache
    assert memo._in_flight == {}
    assert memo.stats()["in_flight"] == 0

    # Next call must recompute instead of hitting a resurrected stale entry.
    inner.release.set()
    assert memo.embed_query("q") == [2.0]
    assert inner.calls == 2


def test_clear_mid_fetch_does_not_resurrect_models_cache(
    monkeypatch,
) -> None:
    inner_started = threading.Event()
    release = threading.Event()
    done = threading.Event()
    old_cache = loaders._models_cache
    old_generation = loaders._models_cache_generation
    old_fetching = loaders._models_fetching_event.is_set()

    def fake_fetch() -> list[str]:
        inner_started.set()
        assert release.wait(5.0) is True
        return ["stale-model"]

    monkeypatch.setattr(loaders, "_fetch_available_models", fake_fetch)
    try:
        loaders._models_cache = None
        loaders._models_fetching_event.clear()

        def run() -> None:
            try:
                loaders._bg_fetch_models_task()
            finally:
                done.set()

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        assert inner_started.wait(5.0) is True

        loaders.clear_available_models_cache()
        release.set()
        assert done.wait(5.0) is True
        thread.join(timeout=5.0)
        assert not thread.is_alive()
        assert loaders._models_cache is None
    finally:
        release.set()
        loaders._models_cache = old_cache
        loaders._models_cache_generation = old_generation
        if old_fetching:
            loaders._models_fetching_event.set()
        else:
            loaders._models_fetching_event.clear()
