"""Vector-cache hit path must honor a cancel that lands during cache load."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

import core.pipeline_builder as pb
from core.pipeline_builder import PipelineBuilder


@pytest.mark.asyncio
async def test_cache_load_cancel_aborts_before_register(monkeypatch):
    cancelled = {"v": False}

    class FakeCache:
        def __init__(self, *args, **kwargs):
            pass

        def load(self, embedder):
            # The user clicks Cancel while the cache is loading from disk.
            cancelled["v"] = True
            return (["split"], "vector_store", "bm25")

    monkeypatch.setattr(pb, "VectorStoreCache", FakeCache)
    monkeypatch.setattr(pb, "ENABLE_VECTOR_CACHE", True)

    builder = PipelineBuilder(session_id="cache-cancel-test")
    register = AsyncMock()
    monkeypatch.setattr(builder, "_register_and_finalize", register)

    embedder = MagicMock()
    embedder.model = "fake-embedder"

    with pytest.raises(asyncio.CancelledError):
        await builder._build_impl(
            "/tmp/x.pdf",
            "x.pdf",
            embedder,
            "hash-cancel",
            None,
            lambda: cancelled["v"],
        )

    register.assert_not_called()
