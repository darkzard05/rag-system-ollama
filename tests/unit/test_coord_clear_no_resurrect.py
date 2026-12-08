"""A queued write-behind insert must not resurrect a cleared file hash.

Behavior under test: while the write-behind worker holds a queued
insert for hash X, clear_cache(X) completes; when the worker later
flushes that pre-clear insert, the row must stay gone. A save issued
after the clear is a new write and must still land.
"""

import asyncio
import contextlib
import importlib
import threading

import pytest

from cache.coord_cache import coord_cache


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


def test_clear_cache_blocks_queued_write_resurrection(isolated_coord_db, monkeypatch):
    entered = threading.Event()
    gate = threading.Event()
    real_insert = coord_cache._insert_coords_with_retry

    async def blocking_insert(file_hash, page_num, coords, *args, **kwargs):
        if file_hash == "hashX" and not entered.is_set():
            entered.set()
            await asyncio.to_thread(gate.wait, 30)
        await real_insert(file_hash, page_num, coords, *args, **kwargs)

    monkeypatch.setattr(coord_cache, "_insert_coords_with_retry", blocking_insert)

    async def scenario():
        assert await coord_cache.save_coords("hashX", 1, [(0, 0, 10, 10, "word")])
        picked_up = await asyncio.to_thread(entered.wait, 10)
        assert picked_up, "worker never picked up the queued write"
        await coord_cache.clear_cache("hashX")
        assert coord_cache.get_coords_sync("hashX", 1) is None
        gate.set()
        # FIFO single worker: once the sentinel lands, the pre-clear
        # insert has been fully processed.
        assert await coord_cache.save_coords("hashOther", 1, [(0, 0, 1, 1, "s")])
        for _ in range(100):
            if await coord_cache.get_coords("hashOther", 1) is not None:
                break
            await asyncio.sleep(0.05)
        else:
            raise AssertionError("sentinel write never landed")
        assert await coord_cache.get_coords("hashX", 1) is None
        # A save after the clear is a new write and must land.
        assert await coord_cache.save_coords("hashX", 1, [(0, 0, 5, 5, "new")])
        for _ in range(100):
            result = await coord_cache.get_coords("hashX", 1)
            if result is not None:
                break
            await asyncio.sleep(0.05)
        else:
            raise AssertionError("post-clear save never landed")
        assert result is not None
        assert result[0]["word"] == "new"

    asyncio.run(scenario())
