"""Keep coord-cache TTL in one place instead of every read path.

The same stale-coordinate defect was fixed four times: single read
(``f692938``), batch read twice (``b6e4f08``, ``1f79ef7``), and the annotation
memo (``2b64bf2``). Each fix patched one more copy of the read code. A new read
path copied from an existing one could omit the check again.

This gate fails any payload-serving SELECT on ``coords`` / ``annotation_memo``
that does not carry the shared predicate. Run it locally and in CI; it is part
of ``pytest tests/unit``.
"""

from __future__ import annotations

import ast
import importlib
import pathlib

coord_cache = importlib.import_module("cache.coord_cache")

_SOURCE_PATH = pathlib.Path(coord_cache.__file__)
_TTL_PREDICATE = coord_cache._TTL_PREDICATE_SQL
_SERVING_TABLES = ("FROM COORDS", "FROM ANNOTATION_MEMO")


def _serving_select_literals(source: str) -> list[str]:
    """Return SQL literals that serve coord/memo payloads for one file."""
    tree = ast.parse(source)
    found: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Constant) or not isinstance(node.value, str):
            continue
        sql = " ".join(node.value.split())
        upper = sql.upper()
        if "SELECT" not in upper or "FILE_HASH" not in upper:
            continue
        if not any(table in upper for table in _SERVING_TABLES):
            continue
        found.append(sql)
    return found


def _missing_ttl_from_literals(literals: list[str]) -> list[str]:
    return [sql for sql in literals if _TTL_PREDICATE not in sql]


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
