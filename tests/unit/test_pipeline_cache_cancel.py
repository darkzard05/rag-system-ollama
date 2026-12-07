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


@pytest.mark.asyncio
async def test_cancel_during_register_aborts_before_commit(monkeypatch):
    """A cancel landing while build_graph compiles inside register must abort.

    The last ``_check()`` in the fresh-build path ran before register; the
    gather inside ``_register_and_finalize`` (register_retrievers +
    build_graph) could take long enough for the user to click Cancel, after
    which the build still cached the engine and reported success.
    """
    from langchain_core.documents import Document

    from core.session import SessionManager

    sid = "register-cancel-test"
    SessionManager.reset()
    SessionManager.init_session(sid)
    cancel = asyncio.Event()
    saved = {"v": False}

    class FakeCache:
        def __init__(self, *args, **kwargs):
            pass

        def load(self, embedder):
            return (None, None, None)

        def save(self, *args):
            saved["v"] = True

    async def fake_load(file_path, file_name, **kwargs):
        return [Document(page_content="hello world body text", metadata={"page": 1})]

    async def fake_split(docs, embedder=None, session_id=None):
        return (
            [Document(page_content="hello world body text", metadata={"page": 1})],
            [],
        )

    async def fake_build_graph():
        cancel.set()
        return "workflow-after-cancel"

    async def _noop(*args, **kwargs):
        return None

    monkeypatch.setattr(pb, "VectorStoreCache", FakeCache)
    monkeypatch.setattr(pb, "ENABLE_VECTOR_CACHE", True)
    monkeypatch.setattr(pb, "load_pdf_docs", fake_load)
    monkeypatch.setattr(pb, "split_documents", fake_split)
    monkeypatch.setattr(pb, "create_vector_store", lambda *a, **k: "vector-store")
    monkeypatch.setattr(pb, "create_bm25_retriever", lambda *a, **k: "bm25")
    monkeypatch.setattr(pb, "build_graph", fake_build_graph)
    monkeypatch.setattr(pb, "invalidate_graph_cache", lambda: None)
    monkeypatch.setattr(pb, "_schedule_model_preload", _noop)

    builder = PipelineBuilder(session_id=sid)
    monkeypatch.setattr(builder, "_invalidate_caches_on_index", _noop)
    rm = MagicMock()
    rm.register_retrievers = AsyncMock(return_value=None)
    monkeypatch.setattr(pb, "get_resource_manager", lambda: rm)

    embedder = MagicMock()
    embedder.model = "fake-model"

    with pytest.raises(asyncio.CancelledError):
        await builder.build(
            file_path="A.pdf",
            file_name="A.pdf",
            embedder=embedder,
            cancel=cancel,
            file_hash="hash-A",
        )

    assert saved["v"] is False
    committed = SessionManager.get("pipeline_committed_file", session_id=sid)
    assert getattr(committed, "file_hash", None) != "hash-A"
