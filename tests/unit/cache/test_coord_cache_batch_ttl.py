"""RT-R1-001: batch coord reads must apply the same TTL as single-page reads."""

from __future__ import annotations

import asyncio
import importlib
import sqlite3
import time
from pathlib import Path
from typing import Any

import pytest

from cache.coord_cache import CoordCacheManager

FILE_HASH = "ttl-batch"


@pytest.fixture
def manager(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """Fresh singleton with an isolated DB and a synchronous, in-loop ``_submit``."""
    db_dir = tmp_path / "coord_cache"
    db_dir.mkdir()
    mod = importlib.import_module("cache.coord_cache")
    monkeypatch.setattr(mod, "COORD_CACHE_DIR", db_dir)
    monkeypatch.setattr(mod, "COORD_CACHE_DB", db_dir / "coords.db")

    CoordCacheManager._instance = None
    inst = CoordCacheManager()
    inst._create_schema_sync()
    inst._schema_ready = True  # no background eviction loop in this test

    async def _sync_submit(coro: Any) -> Any:
        return await coro

    inst._submit = _sync_submit  # type: ignore[method-assign]
    yield inst
    CoordCacheManager._instance = None


def test_batch_ttl_skips_expired_row_and_keeps_fresh_row(manager: Any) -> None:
    """Expired rows must be absent from ``get_coords_batch``; fresh rows remain."""
    mod = importlib.import_module("cache.coord_cache")
    expired_at = time.time() - (mod.CACHE_TTL_DAYS + 1) * 86400
    with sqlite3.connect(mod.COORD_CACHE_DB) as conn:
        conn.executemany(
            "INSERT OR REPLACE INTO coords "
            "(file_hash, page_num, coords, created_at) VALUES (?, ?, ?, ?)",
            [
                (FILE_HASH, 7, b'[{"x": 7}]', expired_at),
                (FILE_HASH, 8, b'[{"x": 8}]', time.time()),
            ],
        )
        conn.commit()

    async def _read() -> dict[int, list[dict[str, Any]]]:
        try:
            return await manager.get_coords_batch(FILE_HASH, [7, 8])
        finally:
            if manager._conn is not None:
                await manager._conn.close()
                manager._conn = None

    batch = asyncio.run(_read())
    assert 7 not in batch
    assert batch[8] == [{"x": 8}]
