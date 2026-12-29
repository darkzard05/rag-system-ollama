"""Keep coord-cache TTL in one place instead of every read path.

The same stale-coordinate defect was fixed four times: single read
(``f692938``), batch read twice (``b6e4f08``, ``1f79ef7``), and the annotation
memo (``2b64bf2``). Each fix patched one more copy of the read code. A new read
path copied from an existing one could omit the check again.

This gate fails any payload-serving SELECT on ``coords`` / ``annotation_memo``
that does not carry the shared predicate. SQL is reassembled from AST shapes —
constants, f-strings, ``+`` concatenation, ``.format``, ``%`` formatting,
``str.join``, and local/module constant bindings — so splitting a query across
fragments cannot hide a missing TTL. Run it locally and in CI; it is part of
``pytest tests/unit``.
"""

from __future__ import annotations

import ast
import importlib
import pathlib
import re

coord_cache = importlib.import_module("cache.coord_cache")

_SOURCE_PATH = pathlib.Path(coord_cache.__file__)
_TTL_PREDICATE = " ".join(coord_cache._TTL_PREDICATE_SQL.split())
_SERVING_TABLES_RE = re.compile(r"\bFROM\s+(?:COORDS|ANNOTATION_MEMO)\b")
_PAYLOAD_COLUMNS = frozenset({"COORDS", "ANNOTATIONS"})
_FORMAT_FIELD_RE = re.compile(r"\{[^{}]*\}")
_PERCENT_SPEC_RE = re.compile(r"%%|%(?:\([^)]+\))?[-+ #0]*\d*(?:\.\d+)?[sdifrxXeEgGc]")


def _sql_from_expr(expr: ast.AST, env: dict[str, str]) -> str | None:
    """Resolve one expression to a best-effort SQL template string.

    Placeholders whose runtime value is unknown (f-string interpolations,
    ``.format`` fields, ``%`` specifiers, unknown concat operands) become
    ``?`` so the surrounding query shape stays visible to the classifier.
    """
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        return expr.value
    if isinstance(expr, ast.Name):
        return env.get(expr.id)
    if isinstance(expr, ast.JoinedStr):
        parts: list[str] = []
        for part in expr.values:
            if isinstance(part, ast.Constant) and isinstance(part.value, str):
                parts.append(part.value)
            elif isinstance(part, ast.FormattedValue):
                resolved = _sql_from_expr(part.value, env)
                parts.append(resolved if resolved is not None else " ? ")
        return "".join(parts)
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
        left = _sql_from_expr(expr.left, env)
        right = _sql_from_expr(expr.right, env)
        if left is None and right is None:
            return None
        return (left if left is not None else " ? ") + (
            right if right is not None else " ? "
        )
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Mod):
        template = _sql_from_expr(expr.left, env)
        if template is None:
            return None
        return _PERCENT_SPEC_RE.sub(
            lambda match: "%" if match.group() == "%%" else " ? ", template
        )
    if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute):
        attr = expr.func.attr
        if attr == "format":
            template = _sql_from_expr(expr.func.value, env)
            if template is not None:
                return _FORMAT_FIELD_RE.sub(" ? ", template)
        elif attr == "join" and isinstance(expr.func.value, ast.Constant):
            sep = expr.func.value.value
            if isinstance(sep, str) and expr.args:
                arg = expr.args[0]
                if isinstance(arg, (ast.List, ast.Tuple)):
                    pieces = [
                        _sql_from_expr(element, env) or " ? " for element in arg.elts
                    ]
                    return sep.join(pieces)
    return None


def _nested_stmt_children(node: ast.AST):
    for child in ast.iter_child_nodes(node):
        if isinstance(child, ast.stmt):
            yield child
        elif not isinstance(child, ast.expr):
            yield from _nested_stmt_children(child)


def _iter_scope_statements(scope: ast.AST):
    """Yield statements belonging to one lexical scope (no nested defs)."""
    body = getattr(scope, "body", None)
    if not body:
        return
    stack = list(reversed(body))
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        yield node
        stack.extend(reversed(list(_nested_stmt_children(node))))


def _iter_nested_scopes(scope: ast.AST):
    """Yield direct nested function/class scopes without descending into them."""
    body = getattr(scope, "body", None)
    if not body:
        return
    stack = list(reversed(body))
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            yield node
            continue
        stack.extend(reversed(list(_nested_stmt_children(node))))


def _scope_assignments(statements: list[ast.stmt]) -> list[tuple[str, ast.AST]]:
    pairs: list[tuple[str, ast.AST]] = []
    for st in statements:
        if isinstance(st, ast.Assign):
            for target in st.targets:
                if isinstance(target, ast.Name):
                    pairs.append((target.id, st.value))
        elif isinstance(st, ast.AnnAssign) and st.value is not None:
            if isinstance(st.target, ast.Name):
                pairs.append((st.target.id, st.value))
        elif (
            isinstance(st, ast.AugAssign)
            and isinstance(st.target, ast.Name)
            and isinstance(st.op, ast.Add)
        ):
            pairs.append(
                (
                    st.target.id,
                    ast.BinOp(
                        left=ast.Name(id=st.target.id, ctx=ast.Load()),
                        op=ast.Add(),
                        right=st.value,
                    ),
                )
            )
    return pairs


def _scope_env(
    pairs: list[tuple[str, ast.AST]], base_env: dict[str, str]
) -> dict[str, str]:
    env = dict(base_env)
    for _ in range(8):
        changed = False
        for name, expr in pairs:
            resolved = _sql_from_expr(expr, env)
            if resolved is not None and env.get(name) != resolved:
                env[name] = resolved
                changed = True
        if not changed:
            break
    return env


def _collect_scope(
    scope: ast.AST,
    base_env: dict[str, str],
    scopes: list[tuple[ast.AST, dict[str, str], list[ast.stmt]]],
) -> None:
    statements = list(_iter_scope_statements(scope))
    env = _scope_env(_scope_assignments(statements), base_env)
    scopes.append((scope, env, statements))
    for child in _iter_nested_scopes(scope):
        _collect_scope(child, env, scopes)


def _name_components(expr: ast.AST | None) -> set[str]:
    if expr is None:
        return set()
    if isinstance(expr, ast.Name):
        return {expr.id}
    if isinstance(expr, ast.BinOp):
        return _name_components(expr.left) | _name_components(expr.right)
    if isinstance(expr, ast.JoinedStr):
        names: set[str] = set()
        for part in expr.values:
            if isinstance(part, ast.FormattedValue):
                names |= _name_components(part.value)
        return names
    if (
        isinstance(expr, ast.Call)
        and isinstance(expr.func, ast.Attribute)
        and expr.func.attr in {"format", "join"}
    ):
        return _name_components(expr.func.value)
    if isinstance(expr, (ast.List, ast.Tuple)):
        names = set()
        for element in expr.elts:
            names |= _name_components(element)
        return names
    return set()


def _consumed_names(
    scopes: list[tuple[ast.AST, dict[str, str], list[ast.stmt]]],
) -> set[str]:
    """Names that feed a larger string recomposition (so their own binding
    is a fragment, not a complete query)."""
    consumed: set[str] = set()
    fragment_aliases: list[tuple[str, str]] = []
    for _scope, env, statements in scopes:
        for st in statements:
            if isinstance(st, ast.Assign):
                for target in st.targets:
                    if isinstance(target, ast.Name) and isinstance(st.value, ast.Name):
                        fragment_aliases.append((target.id, st.value.id))
            elif (
                isinstance(st, ast.AugAssign)
                and isinstance(st.target, ast.Name)
                and _sql_from_expr(
                    ast.BinOp(
                        left=ast.Name(id=st.target.id, ctx=ast.Load()),
                        op=ast.Add(),
                        right=st.value,
                    ),
                    env,
                )
                is not None
                and st.target.id in env
            ):
                consumed.add(st.target.id)
            for node in ast.walk(st):
                if not isinstance(node, ast.expr):
                    continue
                if isinstance(node, ast.JoinedStr):
                    for part in node.values:
                        if isinstance(part, ast.FormattedValue):
                            consumed |= _name_components(part.value)
                elif isinstance(node, ast.BinOp) and isinstance(
                    node.op, (ast.Add, ast.Mod)
                ):
                    if _sql_from_expr(node, env) is None:
                        continue
                    if isinstance(node.op, ast.Mod):
                        consumed |= _name_components(node.left)
                    else:
                        consumed |= _name_components(node.left)
                        consumed |= _name_components(node.right)
                elif (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr in {"format", "join", "replace"}
                    and _sql_from_expr(node.func.value, env) is not None
                ):
                    consumed |= _name_components(node.func.value)
                    if node.func.attr == "join" and node.args:
                        consumed |= _name_components(node.args[0])
    for _ in range(16):
        changed = False
        for target_name, source_name in fragment_aliases:
            if target_name in consumed and source_name not in consumed:
                consumed.add(source_name)
                changed = True
        if not changed:
            break
    return consumed


def _check_expr(expr: ast.AST, env: dict[str, str], found: list[str]) -> None:
    if isinstance(expr, ast.Lambda):
        return
    resolved = _sql_from_expr(expr, env)
    if resolved is not None:
        found.append(resolved)
        return
    for child in ast.iter_child_nodes(expr):
        if isinstance(child, ast.expr):
            _check_expr(child, env, found)


def _check_stmt(
    node: ast.AST,
    env: dict[str, str],
    consumed: set[str],
    found: list[str],
) -> None:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return
    if isinstance(node, ast.Assign):
        skip = (
            any(isinstance(t, ast.Name) and t.id in consumed for t in node.targets)
            and _sql_from_expr(node.value, env) is not None
        )
        if not skip:
            _check_expr(node.value, env, found)
        for target in node.targets:
            if not isinstance(target, ast.Name):
                _check_expr(target, env, found)
        return
    if isinstance(node, ast.AnnAssign):
        if node.value is not None:
            skip = (
                isinstance(node.target, ast.Name)
                and node.target.id in consumed
                and _sql_from_expr(node.value, env) is not None
            )
            if not skip:
                _check_expr(node.value, env, found)
        if not isinstance(node.target, ast.Name):
            _check_expr(node.target, env, found)
        return
    if isinstance(node, ast.AugAssign):
        if isinstance(node.target, ast.Name) and node.target.id in env:
            found.append(env[node.target.id])
        _check_expr(node.value, env, found)
        return
    for child in ast.iter_child_nodes(node):
        if isinstance(child, ast.stmt):
            _check_stmt(child, env, consumed, found)
        elif isinstance(child, ast.expr):
            _check_expr(child, env, found)
        else:
            _check_stmt(child, env, consumed, found)


def _split_select_columns(select_clause: str) -> list[str]:
    columns: list[str] = []
    depth = 0
    current: list[str] = []
    for char in select_clause:
        if char == "(":
            depth += 1
        elif char == ")":
            depth = max(0, depth - 1)
        if char == "," and depth == 0:
            columns.append("".join(current))
            current = []
        else:
            current.append(char)
    if current:
        columns.append("".join(current))
    return columns


def _is_serving_select(sql: str) -> bool:
    """True when a SELECT returns cached payload columns from a serving table.

    Eviction/maintenance selects (``SUM(length(coords))``, ``rowid`` scans) are
    not payload reads and stay out of scope; the table filter does not require
    ``file_hash`` so an unfiltered payload read is still caught.
    """
    normalized = " ".join(sql.split())
    upper = normalized.upper()
    select_pos = upper.find("SELECT")
    if select_pos == -1:
        return False
    from_pos = upper.find("FROM", select_pos)
    if from_pos == -1:
        return False
    if not _SERVING_TABLES_RE.search(upper[from_pos:]):
        return False
    select_clause = normalized[select_pos + len("SELECT") : from_pos]
    for column in _split_select_columns(select_clause):
        token = column.strip().upper()
        if " AS " in token:
            token = token.split(" AS ", 1)[0].strip()
        token = token.split(".")[-1].strip()
        if token in _PAYLOAD_COLUMNS:
            return True
    return False


def _serving_select_literals(source: str) -> list[str]:
    """Return reassembled SQL strings that serve coord/memo payloads."""
    tree = ast.parse(source)
    scopes: list[tuple[ast.AST, dict[str, str], list[ast.stmt]]] = []
    _collect_scope(tree, {}, scopes)
    consumed = _consumed_names(scopes)
    found: list[str] = []
    for _scope, env, statements in scopes:
        for st in statements:
            _check_stmt(st, env, consumed, found)
    seen: set[str] = set()
    result: list[str] = []
    for raw in found:
        sql = " ".join(raw.split())
        if not _is_serving_select(sql) or sql in seen:
            continue
        seen.add(sql)
        result.append(sql)
    return result


def _missing_ttl_from_literals(literals: list[str]) -> list[str]:
    predicate = _TTL_PREDICATE.upper()
    return [sql for sql in literals if predicate not in " ".join(sql.split()).upper()]


def _missing_ttl(source: str) -> list[str]:
    return _missing_ttl_from_literals(_serving_select_literals(source))


def test_every_serving_read_carries_the_shared_ttl_predicate() -> None:
    source = _SOURCE_PATH.read_text(encoding="utf-8")
    missing = _missing_ttl(source)
    assert not missing, (
        "Coord/memo read paths must use _COORD_SELECT_SQL / "
        "_COORD_BATCH_SELECT_SQL / _MEMO_SELECT_SQL (TTL in SQL). "
        f"Missing `{_TTL_PREDICATE}` in: {missing}"
    )


def test_shared_read_queries_stay_defined() -> None:
    """The three read queries are the supported way to read cached payloads."""
    for name in (
        "_COORD_SELECT_SQL",
        "_COORD_BATCH_SELECT_SQL",
        "_MEMO_SELECT_SQL",
    ):
        sql = getattr(coord_cache, name)
        assert _TTL_PREDICATE in sql, f"{name} must apply the shared TTL predicate"


def test_gate_rejects_the_pre_fix_batch_query() -> None:
    """The gate must fail on the real past mistake, not only on the fixed code."""
    past = (
        "SELECT page_num, coords, created_at FROM coords "
        "WHERE file_hash = ? AND page_num IN (?)"
    )
    assert _missing_ttl_from_literals([past]), (
        "old batch SELECT without TTL must be rejected"
    )


def test_gate_rejects_split_fstring_format_and_constant_queries() -> None:
    """A serving query split across path shapes cannot hide a missing TTL."""
    shapes = {
        "f-string": (
            "def f(placeholders):\n"
            '    query = f"SELECT page_num, coords FROM coords '
            'WHERE file_hash = ? AND page_num IN ({placeholders})"\n'
            "    return query\n"
        ),
        "concat literals": (
            'QUERY = "SELECT coords FROM coords WHERE file_hash = ?"\n'
            'QUERY += " AND page_num = ?"\n'
        ),
        "plus variables": (
            'BASE = "SELECT coords FROM coords WHERE file_hash = ? "\n'
            'FILTER = "AND page_num = ?"\n'
            "def f():\n    return BASE + FILTER\n"
        ),
        "format template": (
            'TEMPLATE = ("SELECT annotations FROM annotation_memo "\n'
            '"WHERE file_hash = ? AND page_num IN ({ph})")\n'
            "def f(ph):\n    return TEMPLATE.format(ph=ph)\n"
        ),
        "percent template": (
            'def f():\n    return ("SELECT coords FROM coords "\n'
            '"WHERE file_hash = ? AND page_num = %s" % 1)\n'
        ),
        "parenthesized f-string": (
            "def f(ph):\n"
            '    return ("SELECT annotations FROM annotation_memo "\n'
            '            f"WHERE file_hash = ? AND page_num IN ({ph})")\n'
        ),
        "join": (
            "def f():\n"
            '    return " ".join(["SELECT coords FROM coords", '
            '"WHERE file_hash = ? AND page_num = ?"])\n'
        ),
        "unfiltered payload read": (
            'def f():\n    return "SELECT coords FROM coords WHERE page_num = ?"\n'
        ),
        "local constant": (
            "def f():\n"
            '    sql = "SELECT annotations FROM annotation_memo "\n'
            '    sql += "WHERE page_num = ?"\n'
            "    return sql\n"
        ),
    }
    for name, source in shapes.items():
        assert _missing_ttl(source), name


def test_gate_spares_maintenance_selects_ttl_queries_and_other_strings() -> None:
    """Non-payload queries and TTL-carrying reassembled queries stay clean."""
    clean = {
        "current module source": _SOURCE_PATH.read_text(encoding="utf-8"),
        "size query": (
            "def f():\n"
            '    return "SELECT COALESCE(SUM(length(coords)), 0) FROM coords"\n'
        ),
        "eviction rowid": (
            "def f():\n"
            '    return ("DELETE FROM coords WHERE rowid IN ("\n'
            '            "SELECT rowid FROM coords ORDER BY created_at)")\n'
        ),
        "unrelated select": ('def f():\n    return "SELECT name FROM sqlite_master"\n'),
        "f-string with TTL": (
            "def f(placeholders):\n"
            '    query = (f"SELECT page_num, coords FROM coords "\n'
            '"             WHERE file_hash = ? AND page_num IN ({placeholders}) "\n'
            '"             AND CAST(created_at AS REAL) >= ?")\n'
            "    return query\n"
        ),
        "plus with TTL fragment": (
            'BASE = "SELECT coords FROM coords WHERE file_hash = ? "\n'
            'TAIL = "AND CAST(created_at AS REAL) >= ?"\n'
            "def f():\n    return BASE + TAIL\n"
        ),
        "format with TTL": (
            'TEMPLATE = ("SELECT annotations FROM annotation_memo "\n'
            '"WHERE file_hash = ? AND page_num IN ({ph}) "\n'
            '"AND CAST(created_at AS REAL) >= ?")\n'
            "def f(ph):\n    return TEMPLATE.format(ph=ph)\n"
        ),
        "comment only": (
            "def f():\n"
            '    # "SELECT coords FROM coords WHERE file_hash = ?"\n'
            '    return "SELECT 1"\n'
        ),
    }
    for name, source in clean.items():
        assert _missing_ttl(source) == [], name


def _git_show(rev: str, path: str) -> str:
    import subprocess

    return subprocess.check_output(
        ["git", "show", f"{rev}:{path}"],
        cwd=pathlib.Path(__file__).resolve().parents[2],
        text=True,
        encoding="utf-8",
    )


def test_gate_rejects_real_pre_fix_queries() -> None:
    """Proof: the widened detector catches the real past mistakes whose SQL
    was an f-string or split across the pre-shared-query sources."""
    for rev in (
        "f692938^",
        "b6e4f08^",
        "1f79ef7^",
        "2b64bf2^",
    ):
        source = _git_show(rev, "src/cache/coord_cache.py")
        missing = _missing_ttl(source)
        assert missing, f"pre-fix {rev} serving queries without TTL went undetected"
        # The batch f-string existed at these revisions and must be among them.
        assert any("page_num IN" in sql for sql in missing), (rev, missing)
