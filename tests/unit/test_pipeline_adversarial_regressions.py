"""Regressions for weaknesses found by adversarial pipeline review."""

import asyncio
import importlib
import sqlite3
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from langchain_core.documents import Document

import core.graph._grade_verify as gv
from cache.coord_cache import CoordCacheManager
from core.build_state import (
    BuildEvent,
    BuildPhase,
    apply_event,
    initial_build_state,
)
from core.graph._generate import format_context
from core.graph._grade_verify import grade_documents
from core.graph._graph_core import _recover_citations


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
            Document(page_content="a", metadata={"rerank_score": 0.5}),
            Document(page_content="b", metadata={"rerank_score": 0.4}),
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
