"""Cache stats accounting must stay accurate and isolated from callers.

Behavior under test: after clear() or expiry eviction the reported
memory accounting returns to zero for an empty cache, and mutating a
stats object returned by get_stats() never rewrites the cache's own
counters. Both are observable through the public CacheBackend API.
"""

import asyncio

from services.optimization.backends import (
    DiskCache,
    MemoryCache,
    ObjectCache,
    SemanticCache,
)


async def test_memory_clear_resets_memory_accounting() -> None:
    cache: MemoryCache[str] = MemoryCache()
    await cache.set("a", "x" * 100)
    assert cache.get_stats().total_memory_bytes > 0

    await cache.clear()

    stats = cache.get_stats()
    assert stats.cache_size == 0
    assert stats.total_memory_bytes == 0


async def test_memory_expired_entry_releases_memory_accounting() -> None:
    cache: MemoryCache[str] = MemoryCache()
    await cache.set("a", "x" * 100, ttl_seconds=0.01)
    await asyncio.sleep(0.05)

    assert await cache.get("a") is None

    stats = cache.get_stats()
    assert stats.cache_size == 0
    assert stats.total_memory_bytes == 0


async def test_memory_get_stats_returns_isolated_copy() -> None:
    cache: MemoryCache[str] = MemoryCache()
    await cache.set("a", "x")
    await cache.get("a")

    stats = cache.get_stats()
    stats.total_hits = 99999

    assert cache.get_stats().total_hits == 1


async def test_object_get_stats_returns_isolated_copy() -> None:
    cache: ObjectCache[str] = ObjectCache()
    await cache.set("a", "x")
    await cache.get("a")

    stats = cache.get_stats()
    stats.total_hits = 99999

    assert cache.get_stats().total_hits == 1


def test_disk_get_stats_returns_isolated_copy(tmp_path) -> None:
    cache: DiskCache[str] = DiskCache(cache_dir=str(tmp_path))
    cache.stats.total_hits = 3

    stats = cache.get_stats()
    stats.total_hits = 99999

    assert cache.get_stats().total_hits == 3


def test_semantic_get_stats_returns_isolated_copy() -> None:
    cache: SemanticCache[str] = SemanticCache()

    stats = cache.get_stats()
    stats.total_hits = 99999

    assert cache.get_stats().total_hits == 0
