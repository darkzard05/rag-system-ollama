"""Regressions for weaknesses found by adversarial pipeline review."""

import asyncio
import importlib
import sqlite3
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from langchain_core.documents import Document

import core.async_reranker as ar
import core.graph._grade_verify as gv
import core.graph._retrieval as ret
import core.pipeline_builder as pb
import core.retriever_factory as rf
from cache.coord_cache import CoordCacheManager
from cache.vector_cache import EngineCacheManager
from core.build_state import (
    BuildEvent,
    BuildPhase,
    apply_event,
    initial_build_state,
)
from core.chunking import _postprocess_metadata
from core.graph._generate import format_context
from core.graph._grade_verify import grade_documents
from core.graph._graph_core import _recover_citations
from core.session import SessionManager


def test_format_context_coerces_non_numeric_score() -> None:
    doc = Document(
        page_content="body",
        metadata={"doc_id": "d1", "score": "0.91"},
    )

    context = format_context([doc])

    assert "[score:0.910]" in context


async def _grade_with_content(content: str) -> dict[str, object]:
    state = {
        "input": "q",
        "relevant_docs": [
            Document(
                page_content="a",
                metadata={"rerank_score": 0.5, "rerank_engine": "flashrank"},
            ),
            Document(
                page_content="b",
                metadata={"rerank_score": 0.4, "rerank_engine": "flashrank"},
            ),
        ],
        "retry_count": 0,
        "is_cached": False,
        "intent": "rag",
    }
    llm = MagicMock()
    json_llm = AsyncMock()
    json_llm.ainvoke.return_value = SimpleNamespace(content=content)
    llm.bind.return_value = json_llm

    async def _aenter(*args: object, **kwargs: object) -> None:
        return None

    async def _aexit(*args: object, **kwargs: object) -> bool:
        return False

    with (
        patch.object(gv, "get_resource_manager") as rm,
        patch(
            "core.resource_manager.get_resource_manager", return_value=rm.return_value
        ),
        patch.object(gv.ModelManager, "inference_session") as sess,
    ):
        sess.return_value.__aenter__ = _aenter
        sess.return_value.__aexit__ = _aexit
        rm.return_value.use_llm.return_value.__aenter__ = _aenter
        rm.return_value.use_llm.return_value.__aexit__ = _aexit
        result = await grade_documents(
            state, {"configurable": {"llm": llm}}, writer=None
        )
    return result


def test_grade_non_object_json_fails_closed() -> None:
    for content in ("[]", "null", '"generate"'):
        result = asyncio.run(_grade_with_content(content))

        assert result["route"] == "transform"


def test_recover_citations_skips_doc_id_echoed_in_answer() -> None:
    blob = (
        '{"final_answer": "The field "doc_id" identifies sources", '
        '"citations": [{"doc_id": "bbb222", "anchor": "real two"}]'
    )

    assert _recover_citations(blob) == [{"doc_id": "bbb222", "anchor": "real two"}]


def test_build_phase_does_not_regress_at_same_pct() -> None:
    state = initial_build_state("doc.pdf", "h")

    apply_event(state, BuildEvent(BuildPhase.INDEXING, 60))
    apply_event(state, BuildEvent(BuildPhase.CHUNKING, 60))

    assert state.phase == BuildPhase.INDEXING
    assert state.pct == 60


def test_expired_coords_are_not_served(monkeypatch, tmp_path) -> None:
    cc = importlib.import_module("cache.coord_cache")
    cache_dir = tmp_path / "coord_cache"
    db = cache_dir / "coords.db"
    monkeypatch.setattr(cc, "COORD_CACHE_DIR", cache_dir)
    monkeypatch.setattr(cc, "COORD_CACHE_DB", db)
    manager = CoordCacheManager()
    manager._create_schema_sync()

    expired = time.time() - cc.CACHE_TTL_DAYS * 86400 - 60
    payload = cc.orjson.dumps([[1.0, 2.0, 3.0, 4.0, "stale"]])
    with sqlite3.connect(db) as conn:
        conn.execute(
            "INSERT INTO coords (file_hash, page_num, coords, created_at) "
            "VALUES (?, ?, ?, ?)",
            ("ttl", 1, payload, expired),
        )
        conn.execute(
            "INSERT INTO coords (file_hash, page_num, coords, created_at) "
            "VALUES (?, ?, ?, ?)",
            ("ttl", 2, payload, time.time()),
        )

    assert manager.get_coords_sync("ttl", 1) is None
    assert asyncio.run(manager._get_coords_impl("ttl", 1)) is None
    assert manager.get_coords_sync("ttl", 2) is not None


def test_late_engine_is_bound_to_its_build_hash(monkeypatch) -> None:
    sid = "engine-misbind-test"
    SessionManager.reset()
    SessionManager.init_session(sid)
    SessionManager.set("file_hash", "hash-A", session_id=sid)
    engine_a = object()

    async def _build_graph() -> object:
        SessionManager.set("file_hash", "hash-B", session_id=sid)
        return engine_a

    class _Resources:
        async def register_retrievers(self, *args, **kwargs) -> None:
            return None

    async def _noop(*args, **kwargs) -> None:
        return None

    monkeypatch.setattr(pb, "build_graph", _build_graph)
    monkeypatch.setattr(pb, "get_resource_manager", lambda: _Resources())
    monkeypatch.setattr(pb, "invalidate_graph_cache", lambda: None)
    monkeypatch.setattr(pb, "_schedule_model_preload", _noop)
    monkeypatch.setattr(pb.PipelineBuilder, "_invalidate_caches_on_index", _noop)

    asyncio.run(
        pb.PipelineBuilder(session_id=sid)._register_and_finalize(
            "hash-A", object(), object(), fresh_build=False
        )
    )

    assert SessionManager.get("rag_engine_file_hash", session_id=sid) == "hash-A"
    assert EngineCacheManager.get_engine(sid) is None


def test_identical_text_on_different_pages_stays_retrievable(monkeypatch) -> None:
    sid = "duplicate-text-test"
    SessionManager.reset()
    SessionManager.init_session(sid)
    text = "The calibration constant is 42 volts under all specified conditions."
    p1 = Document(page_content=text, metadata={"page": 1, "score": 0.72})
    p2 = Document(page_content=text, metadata={"page": 2, "score": 0.91})

    async def _bm25(*args, **kwargs):
        return [p1]

    async def _faiss(*args, **kwargs):
        return [p2]

    class _Reranker:
        async def rerank(self, docs, **kwargs):
            return docs, [0.5] * len(docs)

    async def _get_reranker():
        return _Reranker()

    monkeypatch.setattr(rf, "search_bm25_with_scores", _bm25)
    monkeypatch.setattr(rf, "search_faiss_with_scores", _faiss)
    monkeypatch.setattr(ar, "get_async_reranker", _get_reranker)

    out = asyncio.run(
        ret.retrieve_and_rerank(
            {"input": "calibration constant"},
            {
                "configurable": {
                    "session_id": sid,
                    "bm25_retriever": object(),
                    "faiss_retriever": object(),
                }
            },
            writer=None,
        )
    )

    pages = [d.metadata.get("page") for d in out["relevant_docs"]]
    assert 1 in pages
    assert 2 in pages


def test_api_build_retargets_the_build_panel(monkeypatch) -> None:
    sid = "api-build-overlap"
    SessionManager.reset()
    SessionManager.init_session(sid)
    SessionManager.init_build_state("A.pdf", "hash-A", session_id=sid)

    class _Embedder:
        model = "fake-embedder"

    class _Resource:
        pass

    async def _load_pdf(*args, **kwargs):
        return [Document(page_content="body B", metadata={"page": 1})]

    async def _split(docs, **kwargs):
        return docs, None

    async def _register(self, *args, **kwargs):
        return None

    monkeypatch.setattr(pb, "ENABLE_VECTOR_CACHE", False)
    monkeypatch.setattr(pb, "compute_file_hash", lambda *a, **k: "hash-B")
    monkeypatch.setattr(pb, "load_pdf_docs", _load_pdf)
    monkeypatch.setattr(pb, "split_documents", _split)
    monkeypatch.setattr(pb, "create_vector_store", lambda *a, **k: _Resource())
    monkeypatch.setattr(pb, "create_bm25_retriever", lambda *a, **k: _Resource())
    monkeypatch.setattr(pb, "_warmup_faiss_import", lambda: None)
    monkeypatch.setattr(pb, "is_test_env", lambda: True)
    monkeypatch.setattr(pb.PipelineBuilder, "_register_and_finalize", _register)

    asyncio.run(
        pb.PipelineBuilder(session_id=sid).build(
            file_path="B.pdf",
            file_name="B.pdf",
            embedder=_Embedder(),
            file_hash="hash-B",
        )
    )

    current = SessionManager.get_build_state(sid)
    assert current is not None
    assert current.file_hash == "hash-B"
    assert current.file_name == "B.pdf"


def test_overlapping_failed_builds_restore_baseline(monkeypatch) -> None:
    sid = "overlap-rollback"
    SessionManager.reset()
    SessionManager.init_session(sid)
    SessionManager.set(
        file_hash="hash-X",
        pdf_file_path="X.pdf",
        last_uploaded_file_name="X.pdf",
        pdf_processed=True,
        session_id=sid,
    )
    a_started = asyncio.Event()
    b_committed = asyncio.Event()
    a_failed = asyncio.Event()

    async def _load_pdf(file_path, file_name, **kwargs):
        if file_name == "A.pdf":
            a_started.set()
            await b_committed.wait()
            raise RuntimeError("A failed")
        await a_started.wait()
        b_committed.set()
        await a_failed.wait()
        raise RuntimeError("B failed")

    monkeypatch.setattr(pb, "load_pdf_docs", _load_pdf)

    async def _run_one(name: str) -> None:
        try:
            await pb.PipelineBuilder(session_id=sid).build(
                file_path=f"{name}.pdf",
                file_name=f"{name}.pdf",
                embedder=object(),
                file_hash=f"hash-{name}",
            )
        except RuntimeError:
            if name == "A":
                a_failed.set()

    async def _run() -> None:
        await asyncio.gather(_run_one("A"), _run_one("B"))

    asyncio.run(_run())

    assert SessionManager.get("file_hash", session_id=sid) == "hash-X"
    assert SessionManager.get("pdf_file_path", session_id=sid) == "X.pdf"


def test_toc_reference_heading_does_not_poison_later_body() -> None:
    docs = [
        Document(
            page_content=f"## Introduction part {i}\nThe answer lives here. " * 3,
            metadata={"page": i + 1},
        )
        for i in range(6)
    ]
    docs.append(
        Document(
            page_content=(
                "# References ... 14\nTable of contents entry only, no bibliography."
            ),
            metadata={"page": 7},
        )
    )
    docs.extend(
        Document(
            page_content=f"## Results part {i}\nModel reaches 671B parameters. " * 3,
            metadata={"page": 8 + i},
        )
        for i in range(5)
    )

    _postprocess_metadata(docs)

    assert docs[6].metadata["is_reference"] is True
    assert [d.metadata["is_reference"] for d in docs[7:]] == [False] * 5


def test_api_query_protects_its_session(monkeypatch) -> None:
    import core.rag_core as rc

    sid = "api-liveness-test"
    SessionManager.reset()
    SessionManager.init_session(sid)
    SessionManager.set("file_hash", "h", session_id=sid)
    started = asyncio.Event()
    release = asyncio.Event()

    class _BlockingEngine:
        async def ainvoke(self, state, config):
            started.set()
            await release.wait()
            return {"response": "late", "relevant_docs": [], "citations": []}

    async def _prepare(*args, **kwargs):
        return {"configurable": {}}

    async def _engine(self):
        return _BlockingEngine()

    monkeypatch.setattr(rc, "prepare_query_config_or_build", _prepare)
    monkeypatch.setattr(rc.RAGSystem, "_get_rag_engine", _engine)

    async def _run():
        rag = rc.RAGSystem(session_id=sid)
        task = asyncio.create_task(rag.aquery("q"))
        await started.wait()
        during = SessionManager.get("is_generating_answer", False, session_id=sid)
        rag.clear_session()
        kept_hash = SessionManager.get("file_hash", None, session_id=sid)
        release.set()
        await task
        return during, kept_hash

    during, kept_hash = asyncio.run(_run())

    assert during is True
    assert kept_hash == "h"
    assert SessionManager.get("is_generating_answer", True, sid) is False


def test_ui_sync_mirrors_a_snapshot(monkeypatch) -> None:
    import streamlit.runtime as runtime
    import streamlit.runtime.scriptrunner as scriptrunner

    monkeypatch.setattr(runtime, "exists", lambda: True)
    monkeypatch.setattr(scriptrunner, "get_script_run_ctx", lambda: object())

    sid = "sync-snapshot-test"
    SessionManager.reset()
    SessionManager.init_session(sid)
    mirrored: dict[str, object] = {}

    class _Adapter:
        def write(self, key, value) -> None:
            mirrored[key] = value

        def read(self, key, default=None):
            return default

        def delete(self, key) -> None:
            mirrored.pop(key, None)

    monkeypatch.setattr(SessionManager, "_ui_sync", _Adapter())
    SessionManager.add_status_log("first", session_id=sid)
    SessionManager.sync_to_streamlit(session_id=sid)

    SessionManager.add_status_log("second", session_id=sid)

    assert mirrored["status_logs"] == ["first"]


def test_aquery_returns_graph_citations(monkeypatch) -> None:
    import core.rag_core as rc

    sid = "aquery-citations-test"
    SessionManager.reset()
    SessionManager.init_session(sid)
    SessionManager.set("file_hash", "h1", session_id=sid)
    citations = [{"doc_id": "abc", "text_span": "exact words", "page": 2}]

    class _Engine:
        async def ainvoke(self, state, config):
            return {
                "response": "answer",
                "relevant_docs": [],
                "citations": citations,
            }

    async def _prepare(*args, **kwargs):
        return {"configurable": {}}

    async def _engine(self):
        return _Engine()

    monkeypatch.setattr(rc, "prepare_query_config_or_build", _prepare)
    monkeypatch.setattr(rc.RAGSystem, "_get_rag_engine", _engine)

    result = asyncio.run(rc.RAGSystem(session_id=sid).aquery("q"))

    assert result["citations"] == citations


def test_grade_uses_document_engine_not_last_created_reranker(monkeypatch) -> None:
    sid = "grade-engine-leak-test"
    SessionManager.reset()
    SessionManager.init_session(sid)
    monkeypatch.setattr(ar, "_rerank_engine_active", "semantic")

    state = {
        "input": "q",
        "relevant_docs": [
            Document(
                page_content="a",
                metadata={"rerank_score": 0.5, "rerank_engine": "flashrank"},
            ),
            Document(
                page_content="b",
                metadata={"rerank_score": 0.4, "rerank_engine": "flashrank"},
            ),
        ],
        "retry_count": 0,
        "is_cached": False,
        "intent": "rag",
    }
    llm = MagicMock()
    json_llm = AsyncMock()
    json_llm.ainvoke.return_value = SimpleNamespace(
        content=(
            '{"action": "rewrite", "is_relevant": false, "reason": "weak", '
            '"optimized_query": "better query"}'
        )
    )
    llm.bind.return_value = json_llm

    async def _aenter(*args: object, **kwargs: object) -> None:
        return None

    async def _aexit(*args: object, **kwargs: object) -> bool:
        return False

    with (
        patch.object(gv, "get_resource_manager") as rm,
        patch(
            "core.resource_manager.get_resource_manager", return_value=rm.return_value
        ),
        patch.object(gv.ModelManager, "inference_session") as sess,
    ):
        sess.return_value.__aenter__ = _aenter
        sess.return_value.__aexit__ = _aexit
        rm.return_value.use_llm.return_value.__aenter__ = _aenter
        rm.return_value.use_llm.return_value.__aexit__ = _aexit
        result = asyncio.run(
            grade_documents(state, {"configurable": {"llm": llm}}, writer=None)
        )

    assert result["route"] == "transform"
