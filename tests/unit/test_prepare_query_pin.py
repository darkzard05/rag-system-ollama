"""Pin prepare_query_config_or_build pinning contracts (B3/O2).

Concurrent self-heal prepares for one hash must build exactly once, and
the returned config must carry the exact file_hash this call pinned so
aquery/astream unpin that hash instead of re-reading the mutable session
hash (which a concurrent upload may have replaced).
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from core.pipeline_builder import prepare_query_config_or_build
from core.resource_manager import get_resource_manager
from core.session import SessionManager


@pytest.mark.asyncio
async def test_prepare_carries_pinned_file_hash_in_config():
    sid = "test-prepare-carrier"
    SessionManager.reset_all_state(sid)
    SessionManager.set("file_hash", "hash_test", session_id=sid)

    with (
        patch(
            "core.model_loader.ModelManager.get_llm", new_callable=AsyncMock
        ) as mock_get_llm,
        patch("core.model_loader.ModelManager.get_embedder", new_callable=AsyncMock),
        patch("core.pipeline_builder.get_resource_manager") as mock_get_rm,
    ):
        mock_get_llm.return_value = MagicMock()
        rm = MagicMock()
        rm.retrievers.get.return_value = (MagicMock(), MagicMock())
        rm.get_retrievers = AsyncMock(return_value=(MagicMock(), MagicMock()))
        mock_get_rm.return_value = rm

        cfg = await prepare_query_config_or_build(sid, model_name="model_a")

    assert cfg["configurable"]["file_hash"] == "hash_test"
    SessionManager.reset_all_state(sid)


@pytest.mark.asyncio
async def test_concurrent_prepare_builds_hash_once():
    sid = "test-prepare-double-build"
    file_hash = "hash-double"
    SessionManager.reset_all_state(sid)
    coordinator = get_resource_manager()
    coordinator.reset()
    try:
        SessionManager.set("llm", SimpleNamespace(model="target-model"), session_id=sid)
        SessionManager.set("llm_model_name", "target-model", session_id=sid)
        SessionManager.set(
            "embedder", SimpleNamespace(model="emb-model"), session_id=sid
        )
        SessionManager.set("embedder_model_name", "emb-model", session_id=sid)
        SessionManager.set("last_selected_embedding_model", "emb-model", session_id=sid)
        SessionManager.set("file_hash", file_hash, session_id=sid)
        SessionManager.set("pdf_file_path", "doc.pdf", session_id=sid)
        SessionManager.set("last_uploaded_file_name", "doc.pdf", session_id=sid)

        build_count = 0

        async def fake_build(**kwargs: object) -> str:
            nonlocal build_count
            build_count += 1
            await asyncio.sleep(0.2)
            vector_store = MagicMock()
            vector_store.as_retriever.return_value = MagicMock()
            # Mirror the real build contract: registration lands under the
            # (file_hash, embedder) pool key prepare looks up.
            pool_key = coordinator.retriever_pool_key(file_hash, "emb-model")
            await coordinator.retrievers.put(pool_key, (vector_store, MagicMock()))
            return "built"

        results = await asyncio.gather(
            prepare_query_config_or_build(sid, "target-model", build_fn=fake_build),
            prepare_query_config_or_build(sid, "target-model", build_fn=fake_build),
        )

        assert build_count == 1
        assert len(results) == 2
        for cfg in results:
            assert cfg["configurable"]["file_hash"] == file_hash
            assert cfg["configurable"]["retriever_embedder_key"] == "emb-model"
    finally:
        coordinator.reset()
        SessionManager.reset_all_state(sid)


@pytest.mark.asyncio
async def test_astream_marks_generating_so_clear_session_defers(monkeypatch):
    """Mid-stream clear_session must not wipe state an in-flight stream owns."""
    from core.rag_core import RAGSystem

    sid = "test-astream-generation-flag"
    SessionManager.reset_all_state(sid)
    SessionManager.init_session(sid)
    SessionManager.set("file_hash", "hashA", session_id=sid)
    SessionManager.set("pdf_file_path", "dummy.pdf", session_id=sid)
    SessionManager.set("last_uploaded_file_name", "dummy.pdf", session_id=sid)
    SessionManager.set("is_generating_answer", False, session_id=sid)
    SessionManager.set("status_logs", ["keep-me"], session_id=sid)

    async def fake_prepare(session_id, model_name=None, build_fn=None):
        return {"configurable": {"session_id": session_id}}

    monkeypatch.setattr("core.rag_core.prepare_query_config_or_build", fake_prepare)

    class FakeEngine:
        async def astream_events(self, *args, **kwargs):
            yield {
                "event": "on_custom_event",
                "name": "status",
                "data": {"msg": "started"},
                "metadata": {"langgraph_node": "generate"},
            }
            await asyncio.sleep(10)

    async def fake_get_engine(self):
        return FakeEngine()

    monkeypatch.setattr(RAGSystem, "_get_rag_engine", fake_get_engine)

    rag = RAGSystem(session_id=sid)
    try:
        stream = await rag.astream("hello")
        first = await asyncio.wait_for(stream.__anext__(), timeout=5)
        assert first[1].get("msg") == "started"
        assert SessionManager.get("is_generating_answer", False, session_id=sid) is True

        rag.clear_session()
        assert "keep-me" in (SessionManager.get("status_logs", session_id=sid) or [])
        assert SessionManager.get("file_hash", session_id=sid) == "hashA"
    finally:
        stream = locals().get("stream")
        if stream is not None:
            await stream.aclose()
        SessionManager.reset_all_state(sid)
