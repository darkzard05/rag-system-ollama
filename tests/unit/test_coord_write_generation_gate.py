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
- Every INSERT OR REPLACE write path is generation-guarded via a live
  ``_generation_stale`` result used in an aborting condition that precedes the
  write (no bare ignored calls, no non-aborting bodies, no guard-after-write).
- SQL matching is case-insensitive and folds concatenated/f-string/.format/
  ``%``-formatted strings, so split or lowercase SQL cannot hide a write path.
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
import re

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
_INSERT_NEEDLE = "INSERT OR REPLACE"
_STALE_ATTR = "_generation_stale"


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


def _resolve_sql_text(expr: ast.AST, env: dict[str, str]) -> str | None:
    """Resolve constant/concatenated/f-string SQL expressions to one string."""
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        return expr.value
    if isinstance(expr, ast.JoinedStr):
        parts: list[str] = []
        for part in expr.values:
            if isinstance(part, ast.Constant) and isinstance(part.value, str):
                parts.append(part.value)
            else:
                parts.append("\x00")
        return "".join(parts)
    if isinstance(expr, ast.BinOp):
        if isinstance(expr.op, ast.Add):
            left = _resolve_sql_text(expr.left, env)
            right = _resolve_sql_text(expr.right, env)
            if left is None and right is None:
                return None
            return (left or "\x00") + (right or "\x00")
        if isinstance(expr.op, ast.Mod):
            left = _resolve_sql_text(expr.left, env)
            if left is not None:
                return re.sub(r"%[diouxXeEfFgGcrsa%]", "\x00", left)
            return None
    if isinstance(expr, ast.Call):
        func = expr.func
        if isinstance(func, ast.Attribute) and func.attr == "format":
            base = _resolve_sql_text(func.value, env)
            if base is not None:
                return re.sub(r"\{[^{}]*\}", "\x00", base)
        elif isinstance(func, ast.Name) and func.id == "str":
            if expr.args:
                return _resolve_sql_text(expr.args[0], env)
    if isinstance(expr, ast.Name):
        return env.get(expr.id)
    return None


def _string_env(candidates: list[ast.AST]) -> dict[str, str]:
    """Fixpoint map of local name -> constant SQL text (multi-hop splits)."""
    assignments: list[tuple[str, ast.AST]] = []
    for node in candidates:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    assignments.append((target.id, node.value))
        elif (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.value is not None
        ):
            assignments.append((node.target.id, node.value))
    env: dict[str, str] = {}
    for _ in range(8):
        changed = False
        for name, value in assignments:
            text = _resolve_sql_text(value, env)
            if text is not None and env.get(name) != text:
                env[name] = text
                changed = True
        if not changed:
            break
    return env


def _contains_sql(
    node: ast.AST, needle: str, *, own_only: bool = False
) -> list[ast.AST]:
    """Return string-expression nodes whose resolved SQL contains ``needle``.

    Matching is case-insensitive (SQLite keywords are) and resolves adjacent
    ``+``/f-string/``.format``/``%`` expressions plus local string variables,
    including multi-hop splits.
    """
    candidates = _own_nodes(node) if own_only else list(ast.walk(node))
    env = _string_env(candidates)
    needle_cf = needle.casefold()
    matches: list[ast.AST] = []
    for sub in candidates:
        if not isinstance(sub, ast.expr):
            continue
        text = _resolve_sql_text(sub, env)
        if text is not None and needle_cf in text.casefold():
            matches.append(sub)
    return matches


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


def _execute_lines(node: ast.AST) -> list[int]:
    return sorted(
        n.lineno
        for n in ast.walk(node)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr in {"execute", "executemany"}
    )


def _test_negates_guard(
    test: ast.AST, guard_ids: set[int], guard_names: set[str]
) -> bool:
    """True when the guard result sits under a ``not`` (inverted abort)."""
    for node in ast.walk(test):
        if not (isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not)):
            continue
        for sub in ast.walk(node.operand):
            if isinstance(sub, ast.Call) and id(sub) in guard_ids:
                return True
            if isinstance(sub, ast.Name) and sub.id in guard_names:
                return True
    return False


def _guard_sites(fn: ast.AST) -> list[tuple[ast.Call, ast.AST]]:
    """``_generation_stale`` calls used in a positive if/while/assert test."""
    own = _own_nodes(fn)
    guard_calls = [
        node
        for node in own
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == _STALE_ATTR
    ]
    guard_ids = {id(call) for call in guard_calls}
    assigned: dict[str, list[ast.Call]] = {}
    for node in own:
        if isinstance(node, ast.Assign):
            value = node.value
            targets = node.targets
        elif (
            isinstance(node, (ast.AnnAssign, ast.NamedExpr)) and node.value is not None
        ):
            value = node.value
            targets = [node.target]
        else:
            continue
        calls = [
            sub
            for sub in ast.walk(value)
            if isinstance(sub, ast.Call) and id(sub) in guard_ids
        ]
        if not calls:
            continue
        for target in targets:
            if isinstance(target, ast.Name):
                assigned.setdefault(target.id, []).extend(calls)
    assigned_names = set(assigned)
    sites: list[tuple[ast.Call, ast.AST]] = []
    seen: set[tuple[int, int]] = set()
    for node in own:
        if not isinstance(node, (ast.If, ast.While, ast.Assert)):
            continue
        test = node.test
        if _test_negates_guard(test, guard_ids, assigned_names):
            continue
        direct = [
            sub
            for sub in ast.walk(test)
            if isinstance(sub, ast.Call) and id(sub) in guard_ids
        ]
        names = {sub.id for sub in ast.walk(test) if isinstance(sub, ast.Name)}
        via_name: list[ast.Call] = []
        for name in names:
            via_name.extend(assigned.get(name, []))
        for call in (*direct, *via_name):
            key = (id(call), id(node))
            if key not in seen:
                seen.add(key)
                sites.append((call, node))
    return sites


def _node_aborts(node: ast.AST) -> bool:
    if isinstance(node, ast.Assert):
        return True
    body = getattr(node, "body", [])
    return any(
        isinstance(sub, (ast.Return, ast.Raise))
        for stmt in body
        for sub in _own_nodes(stmt)
    )


def _aborting_guards(fn: ast.AST) -> list[tuple[ast.Call, ast.AST]]:
    return [(call, cond) for call, cond in _guard_sites(fn) if _node_aborts(cond)]


def _aborting_guard_calls(fn: ast.AST) -> list[ast.Call]:
    calls: list[ast.Call] = []
    seen: set[int] = set()
    for call, _cond in _aborting_guards(fn):
        if id(call) not in seen:
            seen.add(id(call))
            calls.append(call)
    return calls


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
        if _contains_sql(fn, _INSERT_NEEDLE, own_only=True):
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
        if not _contains_sql(fn, _INSERT_NEEDLE):
            continue
        if _calls_attr(fn, "_sync_guarded_insert"):
            continue
        guards = _aborting_guard_calls(fn)
        if not guards:
            problems.append(
                f"{name}: INSERT without a gating aborting {_STALE_ATTR} guard"
            )
            continue
        exec_lines = _execute_lines(fn)
        if exec_lines and min(g.lineno for g in guards) >= min(exec_lines):
            problems.append(f"{name}: generation guard must precede execute")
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
    lock_withs = _with_nodes_holding_lock(owner)
    if len(lock_withs) != 1:
        problems.append("_sync_guarded_insert: needs one _sync_write_lock block")
    else:
        with_node = lock_withs[0]
        if not _calls_attr(with_node, _STALE_ATTR):
            problems.append("_sync_guarded_insert: lock block lacks stale recheck")
        if not _calls_attr(with_node, "execute"):
            problems.append("_sync_guarded_insert: lock block lacks execute")
        if not _calls_attr(with_node, "commit"):
            problems.append("_sync_guarded_insert: lock block lacks commit")
    guards = _aborting_guard_calls(owner)
    if len(guards) < 2:
        problems.append(
            "_sync_guarded_insert: needs precheck + in-lock aborting stale guards"
        )
    if lock_withs:
        with_node = lock_withs[0]
        end_line = with_node.end_lineno or with_node.lineno
        in_lock = [g for g in guards if with_node.lineno <= g.lineno <= end_line]
        precheck = [g for g in guards if g.lineno < with_node.lineno]
        if not precheck:
            problems.append("_sync_guarded_insert: lacks precheck guard before lock")
        if not in_lock:
            problems.append("_sync_guarded_insert: lock block lacks aborting recheck")
        else:
            exec_lines = _execute_lines(with_node)
            if exec_lines and min(g.lineno for g in in_lock) >= min(exec_lines):
                problems.append("_sync_guarded_insert: lock guard must precede execute")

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


def test_gate_rejects_sql_and_guard_bypass_shapes() -> None:
    """Lowercase/split SQL and ignored/non-gating guard calls are flagged."""
    lowercase_unguarded = """\
class CoordCacheManager:
    def bad(self, file_hash, generation, conn):
        self._generation_stale(file_hash, generation)
        conn.execute("insert or replace into coords (file_hash) values (?)", (file_hash,))
"""
    assert _unguarded_write_sites(lowercase_unguarded), "lowercase SQL / bare guard"

    split_sql = """\
class CoordCacheManager:
    def bad(self, file_hash, generation, conn):
        sql = "INSERT OR " + "REPLACE INTO coords (file_hash) VALUES (?)"
        conn.execute(sql, (file_hash,))
"""
    assert _unguarded_write_sites(split_sql), "concatenated SQL bypassed"

    multi_hop_sql = """\
class CoordCacheManager:
    def bad(self, file_hash, generation, conn):
        head = "insert or replace "
        tail = "into coords (file_hash) values (?)"
        sql = head + tail
        conn.execute(sql, (file_hash,))
"""
    assert _unguarded_write_sites(multi_hop_sql), "multi-hop split SQL bypassed"

    fstring_sql = """\
class CoordCacheManager:
    def bad(self, table, file_hash, generation, conn):
        sql = f"INSERT OR REPLACE INTO {table} (file_hash) VALUES (?)"
        conn.execute(sql, (file_hash,))
"""
    assert _unguarded_write_sites(fstring_sql), "f-string SQL bypassed"

    format_sql = """\
class CoordCacheManager:
    def bad(self, table, file_hash, generation, conn):
        sql = "INSERT OR REPLACE INTO {} (file_hash) VALUES (?)".format(table)
        conn.execute(sql, (file_hash,))
"""
    assert _unguarded_write_sites(format_sql), "format SQL bypassed"

    guard_after_write = """\
class CoordCacheManager:
    def bad(self, file_hash, generation, conn):
        conn.execute("INSERT OR REPLACE INTO coords (file_hash) VALUES (?)", (file_hash,))
        if self._generation_stale(file_hash, generation):
            return False
"""
    assert _unguarded_write_sites(guard_after_write), "guard after execute passed"

    non_aborting_guard = """\
class CoordCacheManager:
    def bad(self, file_hash, generation, conn):
        if self._generation_stale(file_hash, generation):
            logger.warning("stale")
        conn.execute("INSERT OR REPLACE INTO coords (file_hash) VALUES (?)", (file_hash,))
"""
    assert _unguarded_write_sites(non_aborting_guard), "non-aborting guard passed"

    inverted_guard = """\
class CoordCacheManager:
    def bad(self, file_hash, generation, conn):
        if not self._generation_stale(file_hash, generation):
            return False
        conn.execute("INSERT OR REPLACE INTO coords (file_hash) VALUES (?)", (file_hash,))
"""
    assert _unguarded_write_sites(inverted_guard), "negated guard passed"

    ignored_guarded_insert = """\
class CoordCacheManager:
    def _sync_guarded_insert(self, file_hash, generation, conn):
        self._generation_stale(file_hash, generation)
        with self._sync_write_lock:
            self._generation_stale(file_hash, generation)
            conn.execute("INSERT OR REPLACE INTO coords (file_hash) VALUES (?)", (file_hash,))
            conn.commit()
"""
    assert _guarded_insert_violations(ignored_guarded_insert), "ignored guard passed"

    guarded_insert_guard_after_execute = """\
class CoordCacheManager:
    def _sync_guarded_insert(self, file_hash, generation, conn):
        if self._generation_stale(file_hash, generation):
            return False
        with self._sync_write_lock:
            conn.execute("INSERT OR REPLACE INTO coords (file_hash) VALUES (?)", (file_hash,))
            if self._generation_stale(file_hash, generation):
                return False
            conn.commit()
"""
    assert _guarded_insert_violations(guarded_insert_guard_after_execute), (
        "in-lock guard after execute passed"
    )

    good_snippets = [
        """\
class CoordCacheManager:
    def good(self, file_hash, generation, conn):
        if self._generation_stale(file_hash, generation):
            return False
        conn.execute("insert or replace into coords (file_hash) values (?)", (file_hash,))
""",
        """\
class CoordCacheManager:
    def good(self, file_hash, generation, conn):
        sql = "INSERT OR " + "REPLACE INTO coords (file_hash) VALUES (?)"
        stale = self._generation_stale(file_hash, generation)
        if stale:
            raise RuntimeError("stale")
        conn.execute(sql, (file_hash,))
""",
    ]
    for snippet in good_snippets:
        assert _unguarded_write_sites(snippet) == [], snippet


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
