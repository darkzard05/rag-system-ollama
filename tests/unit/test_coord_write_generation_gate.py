"""Pin coord-cache write-generation guards and sync write serialization.

The same resurrection window was closed one path at a time: queued writes
(``bdba848``), pre-extraction sync snapshots (``74bafdf``), immediate
pre-insert recheck (``b13e57e``), and serializing sync saves against clears
(``d4d14c7``). Each fix copied the lock/recheck/insert/rollback sequence into
one more save path, and ``_insert_coords_impl`` re-derived the stale check
inline. A new save path that forgets one piece reopens the class.

This gate enforces:
- ``save_coords_sync`` and ``save_annotation_memo_sync`` delegate to the
  single ``_sync_guarded_insert`` owner (no direct SQL/lock/generation code).
- Only ``_sync_guarded_insert`` and ``_clear_cache_impl`` take the sync write
  lock; the guarded owner rechecks the generation inside the lock before
  executing/committing.
- Every INSERT OR REPLACE write path is generation-guarded via
  ``_generation_stale`` (no inline snapshot comparison).
- Generation bump/reset mutations live only in their owner helpers, and
  ``_clear_cache_impl`` bumps before deleting under the sync write lock.

It runs locally and in CI as part of ``pytest tests/unit``.
"""

from __future__ import annotations

import ast
import asyncio
import contextlib
import importlib
import pathlib

import pytest

coord_cache_module = importlib.import_module("cache.coord_cache")
coord_cache = coord_cache_module.coord_cache
_SOURCE_PATH = pathlib.Path(coord_cache_module.__file__)
_GENERATION_ATTRS = {"_write_generations", "_global_write_generation"}
_LOCK_OWNERS = {"_sync_guarded_insert", "_clear_cache_impl"}
_MUTATION_OWNERS = {
    "__new__",
    "_bump_write_generation_locked",
    "_reset_write_generations",
}
_SYNC_SAVES = ("save_coords_sync", "save_annotation_memo_sync")


def _methods(source: str) -> dict[str, ast.FunctionDef | ast.AsyncFunctionDef]:
    tree = ast.parse(source)
    out: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
    for cls in tree.body:
        if not isinstance(cls, ast.ClassDef):
            continue
        for node in cls.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                out[node.name] = node
    return out


def _own_nodes(fn: ast.AST) -> list[ast.AST]:
    """Nodes of ``fn`` excluding nested function/lambda bodies."""
    nodes: list[ast.AST] = [fn]
    stack = list(ast.iter_child_nodes(fn))
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            continue
        nodes.append(node)
        stack.extend(ast.iter_child_nodes(node))
    return nodes


def _contains_sql(
    node: ast.AST, needle: str, *, own_only: bool = False
) -> list[ast.Constant]:
    candidates = _own_nodes(node) if own_only else list(ast.walk(node))
    return [
        sub
        for sub in candidates
        if isinstance(sub, ast.Constant)
        and isinstance(sub.value, str)
        and needle in sub.value
    ]


def _calls_attr(node: ast.AST, attr: str) -> list[ast.Call]:
    return [
        sub
        for sub in ast.walk(node)
        if isinstance(sub, ast.Call)
        and isinstance(sub.func, ast.Attribute)
        and sub.func.attr == attr
    ]


def _is_lock_context(item: ast.withitem) -> bool:
    expr = item.context_expr
    return isinstance(expr, ast.Attribute) and expr.attr == "_sync_write_lock"


def _with_nodes_holding_lock(node: ast.AST) -> list[ast.With]:
    return [
        sub
        for sub in ast.walk(node)
        if isinstance(sub, ast.With)
        and any(_is_lock_context(item) for item in sub.items)
    ]


def _sync_lock_functions(source: str) -> list[str]:
    return sorted(
        name for name, fn in _methods(source).items() if _with_nodes_holding_lock(fn)
    )


def _direct_sync_save_violations(source: str) -> list[str]:
    problems: list[str] = []
    methods = _methods(source)
    for name in _SYNC_SAVES:
        fn = methods.get(name)
        if fn is None:
            problems.append(f"{name}: missing")
            continue
        if not _calls_attr(fn, "_sync_guarded_insert"):
            problems.append(f"{name}: does not delegate to _sync_guarded_insert")
        if _contains_sql(fn, "INSERT OR REPLACE", own_only=True):
            problems.append(f"{name}: contains direct INSERT SQL")
        if _with_nodes_holding_lock(fn):
            problems.append(f"{name}: holds _sync_write_lock directly")
    return problems


def _generation_mutation_functions(source: str) -> list[str]:
    found: set[str] = set()
    for name, fn in _methods(source).items():
        for node in ast.walk(fn):
            targets: list[ast.AST] = []
            if isinstance(node, ast.Assign):
                targets.extend(node.targets)
            elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
                targets.append(node.target)
            for target in targets:
                attr_target = (
                    target.value if isinstance(target, ast.Subscript) else target
                )
                if (
                    isinstance(attr_target, ast.Attribute)
                    and attr_target.attr in _GENERATION_ATTRS
                ):
                    found.add(name)
    return sorted(found)


def _unguarded_write_sites(source: str) -> list[str]:
    problems: list[str] = []
    for name, fn in _methods(source).items():
        if (
            _contains_sql(fn, "INSERT OR REPLACE")
            and not _calls_attr(fn, "_generation_stale")
            and not _calls_attr(fn, "_sync_guarded_insert")
        ):
            problems.append(f"{name}: INSERT without _generation_stale")
    return problems


def _inline_snapshot_comparisons(source: str) -> list[str]:
    problems: list[str] = []
    for name, fn in _methods(source).items():
        if name == "_generation_stale":
            continue
        for node in ast.walk(fn):
            if not isinstance(node, ast.Compare):
                continue
            calls_snapshot = any(
                isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Attribute)
                and sub.func.attr == "_write_generation_snapshot"
                for sub in ast.walk(node)
            )
            if calls_snapshot:
                problems.append(f"{name}:{node.lineno}: inline snapshot comparison")
    return problems


def _guarded_insert_violations(source: str) -> list[str]:
    methods = _methods(source)
    problems: list[str] = []
    owner = methods.get("_sync_guarded_insert")
    if owner is None:
        return ["missing _sync_guarded_insert"]
    if len(_calls_attr(owner, "_generation_stale")) < 2:
        problems.append("_sync_guarded_insert: needs precheck + in-lock recheck")
    lock_withs = _with_nodes_holding_lock(owner)
    if len(lock_withs) != 1:
        problems.append("_sync_guarded_insert: needs one _sync_write_lock block")
    else:
        with_node = lock_withs[0]
        if not _calls_attr(with_node, "_generation_stale"):
            problems.append("_sync_guarded_insert: lock block lacks stale recheck")
        if not _calls_attr(with_node, "execute"):
            problems.append("_sync_guarded_insert: lock block lacks execute")
        if not _calls_attr(with_node, "commit"):
            problems.append("_sync_guarded_insert: lock block lacks commit")

    clear = methods.get("_clear_cache_impl")
    if clear is None:
        problems.append("missing _clear_cache_impl")
        return problems
    clear_withs = _with_nodes_holding_lock(clear)
    if len(clear_withs) != 1:
        problems.append("_clear_cache_impl: needs one _sync_write_lock block")
        return problems
    with_node = clear_withs[0]
    bumps = _calls_attr(with_node, "_bump_write_generation_locked")
    if not bumps:
        problems.append("_clear_cache_impl: lock block lacks generation bump")
        return problems
    deletes = _contains_sql(with_node, "DELETE FROM")
    if deletes and min(b.lineno for b in bumps) >= min(d.lineno for d in deletes):
        problems.append("_clear_cache_impl: generation bump must precede DELETE")
    return problems


def test_sync_write_lock_has_only_owner_functions() -> None:
    functions = _sync_lock_functions(_SOURCE_PATH.read_text(encoding="utf-8"))
    assert set(functions) == _LOCK_OWNERS, (
        "Sync writes must delegate to _sync_guarded_insert instead of taking "
        f"_sync_write_lock in another path: {functions}"
    )


def test_sync_saves_delegate_to_guarded_insert() -> None:
    source = _SOURCE_PATH.read_text(encoding="utf-8")
    problems = _direct_sync_save_violations(source)
    assert not problems, (
        f"Sync save paths duplicate the guarded write sequence: {problems}"
    )


def test_generation_state_mutated_only_by_owner_helpers() -> None:
    source = _SOURCE_PATH.read_text(encoding="utf-8")
    mutators = set(_generation_mutation_functions(source))
    assert mutators == _MUTATION_OWNERS, (
        "Write-generation state must be bumped/reset only by its owner "
        f"helpers: {sorted(mutators)}"
    )


def test_every_insert_path_is_generation_guarded() -> None:
    source = _SOURCE_PATH.read_text(encoding="utf-8")
    problems = _unguarded_write_sites(source)
    problems.extend(_inline_snapshot_comparisons(source))
    problems.extend(_guarded_insert_violations(source))
    assert not problems, f"Write-generation guard gap: {problems}"


def test_gate_rejects_the_pre_fix_duplicated_sync_writes() -> None:
    old = """\
class CoordCacheManager:
    def _write_generation_snapshot(self, file_hash):
        return (self._global_write_generation, self._write_generations.get(file_hash, 0))
    def _generation_stale(self, file_hash, generation):
        return generation is not None and generation != self._write_generation_snapshot(file_hash)
    async def _insert_coords_impl(self, file_hash, page_num, coords, generation=None):
        async with self._db_operation() as db:
            if generation is not None and generation != self._write_generation_snapshot(file_hash):
                return
            await db.execute("INSERT OR REPLACE INTO coords (file_hash) VALUES (?)", (file_hash,))
    def save_coords_sync(self, file_hash, page_num, coords, generation=None):
        with self._sync_write_lock:
            if self._generation_stale(file_hash, generation):
                return False
            conn = self._sync_write_conn()
            conn.execute("INSERT OR REPLACE INTO coords (file_hash) VALUES (?)", (file_hash,))
            conn.commit()
    def save_annotation_memo_sync(self, file_hash, page_num, normtext_hash, annotations, generation=None):
        with self._sync_write_lock:
            if self._generation_stale(file_hash, generation):
                return False
            conn = self._sync_write_conn()
            conn.execute("INSERT OR REPLACE INTO annotation_memo (file_hash) VALUES (?)", (file_hash,))
            conn.commit()
    async def _clear_cache_impl(self, file_hash=None):
        with self._sync_write_lock:
            self._write_generations[file_hash] = self._write_generations.get(file_hash, 0) + 1
            await db.execute("DELETE FROM coords WHERE file_hash = ?", (file_hash,))
    async def close(self):
        self._write_generations = {}
        self._global_write_generation = 0
"""
    methods = _methods(old)
    assert set(_sync_lock_functions(old)) != _LOCK_OWNERS
    assert {"save_coords_sync", "save_annotation_memo_sync"} <= set(
        _sync_lock_functions(old)
    )
    assert len(_direct_sync_save_violations(old)) >= 2
    assert {"_clear_cache_impl", "close"} <= set(_generation_mutation_functions(old))
    assert _inline_snapshot_comparisons(old)
    assert "_sync_guarded_insert" not in methods
    assert _guarded_insert_violations(old)


@pytest.fixture
def isolated_coord_db(tmp_path, monkeypatch):
    db_dir = tmp_path / "coord_cache"
    db_dir.mkdir()
    mod = importlib.import_module("cache.coord_cache")
    with contextlib.suppress(Exception):
        asyncio.run(coord_cache.close())
    coord_cache._conn = None
    coord_cache._schema_ready = False
    coord_cache._conn_healthy = False
    monkeypatch.setattr(mod, "COORD_CACHE_DIR", db_dir)
    monkeypatch.setattr(mod, "COORD_CACHE_DB", db_dir / "coords.db")
    yield db_dir
    with contextlib.suppress(Exception):
        asyncio.run(coord_cache.close())


def test_stale_memo_save_does_not_resurrect_cleared_rows(isolated_coord_db) -> None:
    annots = [{"page": 1, "x": 1.0, "y": 2.0, "width": 3.0, "height": 4.0}]
    stale = coord_cache._write_generation_snapshot("memo-h")
    assert coord_cache.save_annotation_memo_sync(
        "memo-h", 1, "n1", annots, generation=stale
    )
    asyncio.run(coord_cache.clear_cache("memo-h"))
    assert not coord_cache.save_annotation_memo_sync(
        "memo-h", 1, "n1", annots, generation=stale
    )
    assert coord_cache.get_annotation_memo_sync("memo-h", 1, "n1") is None

    fresh = coord_cache._write_generation_snapshot("memo-h")
    assert coord_cache.save_annotation_memo_sync(
        "memo-h", 1, "n1", annots, generation=fresh
    )
    assert coord_cache.get_annotation_memo_sync("memo-h", 1, "n1") == annots
