"""One bad write-behind item must not kill the coord worker or close().

Behavior under test: an unserializable coord item is dropped alone
and later good saves still land; close() drains queued 4-tuple items
(generation snapshot included) without raising and persists them.
"""

import asyncio
import contextlib
import importlib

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


async def _poll_coords(file_hash: str, page: int, timeout: float = 5.0):
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        result = await coord_cache.get_coords(file_hash, page)
        if result is not None:
            return result
        await asyncio.sleep(0.05)
    return None


def test_unserializable_item_does_not_kill_worker(isolated_coord_db) -> None:
    async def scenario():
        assert await coord_cache.save_coords("hashbad", 1, [object()])
        await asyncio.sleep(0.5)
        assert await coord_cache.save_coords("hashgood", 1, [(0, 0, 10, 10, "word")])
        result = await _poll_coords("hashgood", 1)
        assert result is not None
        assert coord_cache._worker_task is not None
        assert not coord_cache._worker_task.done()

    asyncio.run(scenario())


def test_close_drains_generation_tagged_items(isolated_coord_db, monkeypatch) -> None:
    async def _noop_ensure_worker() -> None:
        return None

    monkeypatch.setattr(coord_cache, "_ensure_worker_started", _noop_ensure_worker)

    async def scenario():
        assert await coord_cache.save_coords("hashqueued", 1, [(0, 0, 10, 10, "word")])
        await coord_cache.close()

    asyncio.run(scenario())
    assert coord_cache.get_coords_sync("hashqueued", 1) is not None
