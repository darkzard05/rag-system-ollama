"""Pin resource-pool hardening contracts found by interrogation (S2/S3/S5/S6).

- clear() must reset the pin registry, or a reused key stays un-evictable.
- An open build circuit must not hide a resource already in the pool.
- Replacing a pinned entry is deferred to the last unpin, never swapped
  under an in-flight query and never silently lost.
- Async clients are per-event-loop; two loops never share or orphan one.
"""

from __future__ import annotations

import asyncio

import pytest

from core.resource_manager import BaseResourcePool, ClientPool, get_resource_manager


@pytest.mark.asyncio
async def test_clear_resets_pin_registry_so_item_limit_applies() -> None:
    pool: BaseResourcePool[object] = BaseResourcePool(
        "Probe", item_limit=1, byte_limit=10**12
    )
    await pool.put("A", object())
    pool.pin("A")
    assert pool.is_pinned("A")

    pool.clear()
    assert not pool.is_pinned("A")

    first = object()
    second = object()
    await pool.put("A", first)
    await pool.put("B", second)
    assert pool.get("A") is None
    assert pool.get("B") is second


@pytest.mark.asyncio
async def test_circuit_open_does_not_block_pool_hit() -> None:
    coord = get_resource_manager()
    coord.reset()
    try:
        calls = 0

        async def failing_build() -> None:
            nonlocal calls
            calls += 1
            raise RuntimeError("build boom")

        for _ in range(3):
            with pytest.raises(RuntimeError, match="build boom"):
                await coord.get_or_build(coord.retrievers, "hashX", failing_build)
        assert calls == 3

        marker = (object(), object())
        await coord.register_retrievers("hashX", marker[0], marker[1])

        result = await coord.get_or_build(coord.retrievers, "hashX", failing_build)
        assert result[0] is marker[0]
        assert result[1] is marker[1]
        assert calls == 3
    finally:
        coord.reset()


@pytest.mark.asyncio
async def test_pinned_replace_is_deferred_until_last_unpin() -> None:
    pool: BaseResourcePool[object] = BaseResourcePool(
        "Probe", item_limit=10, byte_limit=10**12
    )
    old, new = object(), object()
    assert await pool.put("h", old) is True
    pool.pin("h")
    pool.pin("h")

    assert await pool.put("h", new) is False
    assert pool.get("h") is old

    pool.unpin("h")
    assert pool.get("h") is old
    pool.unpin("h")
    assert pool.get("h") is new


@pytest.mark.asyncio
async def test_register_retrievers_replace_while_pinned_is_deferred() -> None:
    coord = get_resource_manager()
    coord.reset()
    try:
        v_old, v_new = object(), object()
        assert await coord.register_retrievers("hashZ", v_old, object()) is True
        coord.retrievers.pin("hashZ")

        assert await coord.register_retrievers("hashZ", v_new, object()) is False
        got = coord.retrievers.get("hashZ")
        assert got is not None
        assert got[0] is v_old

        coord.retrievers.unpin("hashZ")
        got = coord.retrievers.get("hashZ")
        assert got is not None
        assert got[0] is v_new
    finally:
        coord.reset()


@pytest.mark.asyncio
async def test_retriever_pool_is_keyed_by_embedder_too() -> None:
    """Same file_hash served by a different embedder must rebuild, not reuse.

    The disk cache signature already includes the embedding model; the
    in-memory pool keyed by file_hash alone silently handed back the previous
    embedder's vectors after an embedding-model swap.
    """
    coord = get_resource_manager()
    coord.reset()
    try:
        vs_a, vs_b = object(), object()
        assert (
            await coord.register_retrievers(
                "hashE", vs_a, object(), embedder_key="emb-A"
            )
            is True
        )
        calls = 0

        async def build_b() -> tuple[object, object]:
            nonlocal calls
            calls += 1
            return (vs_b, object())

        result_b = await coord.get_retrievers("hashE", build_b, embedder_key="emb-B")
        assert calls == 1
        assert result_b[0] is vs_b
        coord.unpin_retrievers("hashE", embedder_key="emb-B")

        result_a = await coord.get_retrievers("hashE", build_b, embedder_key="emb-A")
        assert calls == 1
        assert result_a[0] is vs_a
        coord.unpin_retrievers("hashE", embedder_key="emb-A")
    finally:
        coord.reset()


@pytest.mark.asyncio
async def test_unregister_without_embedder_key_removes_all_variants() -> None:
    coord = get_resource_manager()
    coord.reset()
    try:
        await coord.register_retrievers(
            "hashU", object(), object(), embedder_key="emb-A"
        )
        await coord.register_retrievers(
            "hashU", object(), object(), embedder_key="emb-B"
        )
        assert await coord.unregister_retrievers("hashU") is True
        assert coord.retrievers.get("hashU::emb-A") is None
        assert coord.retrievers.get("hashU::emb-B") is None
    finally:
        coord.reset()


def test_client_pool_gives_each_loop_its_own_client() -> None:
    pool = ClientPool()
    seen: list[object] = []

    async def grab_twice() -> None:
        first = await pool.get_async_client("http://probe:11434")
        second = await pool.get_async_client("http://probe:11434")
        assert first is second
        seen.append(first)

    asyncio.run(grab_twice())
    asyncio.run(grab_twice())
    assert len(seen) == 2
    assert seen[0] is not seen[1]
