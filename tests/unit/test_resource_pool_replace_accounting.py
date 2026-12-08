"""Regression: replacing a pool entry must keep byte accounting exact.

Replacing an existing key discounted the old entry's bytes while leaving
it in the pool, so the eviction loop could evict it and subtract those
bytes a second time. ``_current_bytes`` then drifted below the bytes
actually held, corrupting every later eviction decision.
"""

from __future__ import annotations

import random
from typing import Any

import pytest

from core.resource_manager import BaseResourcePool


class _Sized:
    def __init__(self, size: int) -> None:
        self.size = size


class _SizedPool(BaseResourcePool[_Sized]):
    def _get_resource_size(self, resource: Any) -> int:
        return resource.size


def _assert_accounting(pool: _SizedPool, step: int | None = None) -> None:
    actual = sum(v.size for v in pool._pool.values())
    assert pool._current_bytes == actual, (
        f"byte accounting drift at step {step}: "
        f"recorded {pool._current_bytes}, actual {actual}"
    )


@pytest.mark.asyncio
async def test_replace_with_oversize_resource_keeps_accounting() -> None:
    """A single resource larger than byte_limit is still retained (nothing
    evictable remains), and its full size must be accounted."""
    pool = _SizedPool("Test", item_limit=10, byte_limit=100)
    assert await pool.put("k", _Sized(60)) is True
    _assert_accounting(pool)

    assert await pool.put("k", _Sized(120)) is True

    kept = pool.get("k")
    assert kept is not None
    assert kept.size == 120
    assert pool._current_bytes == 120
    _assert_accounting(pool)


@pytest.mark.asyncio
async def test_replacement_under_pressure_evicts_others_and_accounts() -> None:
    pool = _SizedPool("Test", item_limit=10, byte_limit=100)
    await pool.put("a", _Sized(30))
    await pool.put("k", _Sized(60))

    await pool.put("k", _Sized(120))

    assert pool.get("a") is None
    kept = pool.get("k")
    assert kept is not None
    assert kept.size == 120
    _assert_accounting(pool)

    # The next put must evict based on the true 120 bytes held, not a
    # drifted recorded total that would silently admit over-limit bytes.
    await pool.put("x", _Sized(10))
    assert pool.get("k") is None
    kept_x = pool.get("x")
    assert kept_x is not None
    assert kept_x.size == 10
    _assert_accounting(pool)


@pytest.mark.asyncio
async def test_pinned_replacement_applied_on_unpin_keeps_accounting() -> None:
    """The deferred-replacement path in unpin shares the replacing-root:
    discounting the old entry there must not leave it evictable either."""
    pool = _SizedPool("Test", item_limit=10, byte_limit=100)
    await pool.put("k", _Sized(60))
    pool.pin("k")

    assert await pool.put("k", _Sized(120)) is False
    still_old = pool.get("k")
    assert still_old is not None
    assert still_old.size == 60

    pool.unpin("k")

    kept = pool.get("k")
    assert kept is not None
    assert kept.size == 120
    assert pool._current_bytes == 120
    _assert_accounting(pool)


@pytest.mark.asyncio
async def test_pool_byte_accounting_fuzz() -> None:
    pool = _SizedPool("Test", item_limit=10, byte_limit=100)
    rng = random.Random(0)

    for step in range(200):
        key = rng.choice(["a", "b", "c"])
        if rng.random() < 0.2:
            await pool.remove(key)
        else:
            await pool.put(key, _Sized(rng.randint(1, 150)))
        _assert_accounting(pool, step)
