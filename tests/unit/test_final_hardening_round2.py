"""Second-round hardening pins from the final-diff adversarial review.

Each test drives a public entry point and observes emitted/rendered/stored
results: duplicate-key streamed numeric citations must converge with the
final mapping after consumer merge; broken-JSON recovery must skip empty
and null alias values like the valid-path coercion and take the last
duplicate mapping key; prewarm session-sequence state must survive other
sessions' submissions; memo and viewer guards must drop (never raise on)
non-finite, truncating, or huge-integer fields; malformed page metadata
and ``None`` documents must degrade per-document instead of killing
extraction; a replaced pass with null/non-list citations must record an
empty list rather than stale or malformed citations; and the loose
highlight fallback must not paint one ambiguous run at several loci.
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib
import os
from concurrent.futures import Future
from contextlib import ExitStack
from typing import Any
from unittest import mock
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.documents import Document

os.environ.setdefault("IS_CI_TEST", "true")

import core.graph._generate as gen
from common.utils import extract_annotations_from_docs
from core.graph._graph_core import _recover_citations
from core.rag_core import RAGSystem
from core.session import SessionManager
from ui.components import reference_plan as rp
from ui.components.streaming_core import merge_citations_add
from ui.components.viewer import _valid_annotations

# ---------------------------------------------------------------------------
# F1: duplicate root keys with numeric ids
# ---------------------------------------------------------------------------


class _FakeChunk:
    response_metadata: dict[str, Any] = {}

    def __init__(self, content: str) -> None:
        self.content = content


def _make_llm(tokens: list[str]) -> MagicMock:
    chunks = [_FakeChunk(t) for t in tokens]

    async def _astream(_messages: Any, config: Any = None) -> Any:
        for chunk in chunks:
            yield chunk

    llm = MagicMock()
    llm.bind.return_value.astream = _astream
    del llm._convert_chunk_to_thought_and_content
    return llm


def _split(text: str, n: int) -> list[str]:
    return [text[i : i + n] for i in range(0, len(text), n)]


async def _aenter(*args: Any, **kwargs: Any) -> Any:
    return None


async def _aexit(*args: Any, **kwargs: Any) -> Any:
    return False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("second_id", "expected_final"),
    [(1, ["doc1"]), (2, ["doc2"])],
)
async def test_duplicate_root_key_numeric_streamed_merges_to_final(
    second_id: int, expected_final: list[str]
) -> None:
    docs = [
        Document(
            page_content=f"content doc{i} alpha beta",
            metadata={"doc_id": f"doc{i}", "page": 1},
        )
        for i in range(3)
    ]
    payload = (
        '{"citations":[{"doc_id":1,"anchor":"alpha"},{"doc_id":2,"anchor":"alpha"}],'
        f'"citations":[{{"doc_id":{second_id},"anchor":"alpha"}}],'
        '"final_answer":"ans","confidence":0.9}'
    )
    events: list[tuple[str, dict[str, Any]]] = []

    async def _capture(name: str, data: dict[str, Any], **kw: Any) -> None:
        events.append((name, data))

    with (
        patch.object(gen, "get_resource_manager") as rm,
        patch.object(gen.ModelManager, "inference_session") as sess,
        patch.object(gen, "_dispatch_event", _capture),
    ):
        sess.return_value.__aenter__ = _aenter
        sess.return_value.__aexit__ = _aexit
        coord = rm.return_value
        coord.use_llm.return_value.__aenter__ = _aenter
        coord.use_llm.return_value.__aexit__ = _aexit
        await gen._generate_pass(
            llm=_make_llm(_split(payload, 7)),
            sys_msg=MagicMock(),
            human_msg=MagicMock(),
            prompt_version="v1",
            config={},
            writer=object(),
            attempt=1,
            docs=docs,
        )

    merged: list[dict[str, Any]] = []
    for name, data in events:
        if name == "citations_add":
            merged = merge_citations_add(
                merged,
                items=[dict(it) for it in data["items"]],
                base_index=data["base_index"],
                arr_len=data["arr_len"],
            )
    finals = [d for n, d in events if n == "citations"]
    final_ids = [c["doc_id"] for c in finals[-1]["citations"]]

    assert final_ids == expected_final
    assert [c["doc_id"] for c in merged] == expected_final


# ---------------------------------------------------------------------------
# F2: recovery alias equivalence
# ---------------------------------------------------------------------------


def test_recovery_skips_empty_id_alias() -> None:
    blob = '{"final_answer":"ok","citations":[{"doc_id":"","id":"docA","anchor":"x"}], BROKEN}'
    assert _recover_citations(blob) == [{"doc_id": "docA", "anchor": "x"}]


def test_recovery_skips_null_id_alias() -> None:
    blob = '{"final_answer":"ok","citations":[{"doc_id":null,"id":"docA","anchor":"x"}], BROKEN}'
    assert _recover_citations(blob) == [{"doc_id": "docA", "anchor": "x"}]


def test_recovery_skips_empty_anchor_alias() -> None:
    blob = (
        '{"final_answer":"ok","citations":[{"doc_id":"docA","anchor":"",'
        '"text_span":"real span"}], BROKEN}'
    )
    assert _recover_citations(blob) == [{"doc_id": "docA", "anchor": "real span"}]


def test_recovery_duplicate_mapping_key_takes_last() -> None:
    blob = (
        '{"final_answer":"ok","citations":'
        '[{"doc:docA":"first","doc:docA":"second"}], BROKEN}'
    )
    assert _recover_citations(blob) == [{"doc_id": "docA", "anchor": "second"}]


# ---------------------------------------------------------------------------
# F4/F5: memo and viewer guards never raise
# ---------------------------------------------------------------------------


def _isolated_coord_cache(tmp_path: Any, monkeypatch: Any) -> Any:
    from cache.coord_cache import coord_cache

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
    return coord_cache


def test_memo_save_drops_malformed_pages_without_raising(
    tmp_path: Any, monkeypatch: Any
) -> None:
    coord_cache = _isolated_coord_cache(tmp_path, monkeypatch)
    try:
        for bad_page in (float("inf"), float("nan"), 1.9, "1_0", 10**400):
            payload = [
                {
                    "page": bad_page,
                    "x": 10.0,
                    "y": 20.0,
                    "width": 30.0,
                    "height": 10.0,
                    "color": "red",
                }
            ]
            assert (
                coord_cache.save_annotation_memo_sync("h-bad", 1, "n-bad", payload)
                is False
            ), bad_page
        huge_geom = [
            {
                "page": 1,
                "x": 10**400,
                "y": 20.0,
                "width": 30.0,
                "height": 10.0,
                "color": "red",
            }
        ]
        assert (
            coord_cache.save_annotation_memo_sync("h-bad", 1, "n-bad2", huge_geom)
            is False
        )
    finally:
        with contextlib.suppress(Exception):
            asyncio.run(coord_cache.close())


def test_viewer_valid_annotations_drop_huge_geometry() -> None:
    valid = {"page": 1, "x": 1.0, "y": 2.0, "width": 3.0, "height": 4.0}
    annotations = [
        {"page": 1, "x": 10**400, "y": 2.0, "width": 3.0, "height": 4.0},
        dict(valid),
    ]

    assert _valid_annotations(annotations) == [valid]


# ---------------------------------------------------------------------------
# F6: malformed page metadata / None documents degrade per document
# ---------------------------------------------------------------------------


def _word(x: float, y: float, text: str) -> tuple[float, float, float, float, str]:
    return (x, y, x + 20.0, y + 10.0, text)


def test_extract_tolerates_inf_page_metadata() -> None:
    doc: dict[str, Any] = {
        "page_content": "alpha beta",
        "metadata": {
            "page": float("inf"),
            "word_coords": [_word(0.0, 100.0, "alpha"), _word(22.0, 100.0, "beta")],
        },
    }
    annotations = extract_annotations_from_docs([doc])
    assert annotations
    assert all(a["page"] == 1 for a in annotations)


def test_extract_skips_none_document_and_keeps_valid() -> None:
    good: dict[str, Any] = {
        "page_content": "alpha beta",
        "metadata": {
            "page": 1,
            "word_coords": [_word(0.0, 100.0, "alpha"), _word(22.0, 100.0, "beta")],
        },
    }
    annotations = extract_annotations_from_docs([None, good])  # type: ignore[list-item]
    assert annotations


def test_extract_skips_inf_page_coords_key() -> None:
    doc: dict[str, Any] = {
        "page_content": "alpha beta",
        "metadata": {
            "page": 1,
            "page_coords": {
                float("inf"): [_word(0.0, 900.0, "alpha")],
                1: [_word(0.0, 100.0, "alpha"), _word(22.0, 100.0, "beta")],
            },
        },
    }
    annotations = extract_annotations_from_docs([doc])
    assert annotations
    assert all(a["page"] == 1 for a in annotations)


# ---------------------------------------------------------------------------
# F8: ambiguous fallback runs paint no locus
# ---------------------------------------------------------------------------


def test_fallback_does_not_paint_ambiguous_repeated_run() -> None:
    content = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu"
    coords = [
        _word(i * 22, 0.0, w)
        for i, w in enumerate(["annual", "report", "results", "header"])
    ]
    coords += [
        _word(i * 22, 50.0, w)
        for i, w in enumerate(["alpha", "beta", "gamma", "filler"])
    ]
    coords += [
        _word(i * 22, 900.0, w)
        for i, w in enumerate(["footer", "alpha", "beta", "gamma", "page", "one"])
    ]
    doc: dict[str, Any] = {
        "page_content": content,
        "metadata": {"doc_id": "d", "page": 1, "word_coords": coords},
    }

    assert extract_annotations_from_docs([doc]) == []


# ---------------------------------------------------------------------------
# F7: rag_core replace recording
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("replace_citations", [None, "bad", 42])
async def test_rag_core_records_empty_for_missing_or_malformed_replace_citations(
    replace_citations: Any,
) -> None:
    sid = "round2-rag-replace"
    rag = RAGSystem(session_id=sid)
    engine = AsyncMock()
    breaker = MagicMock()
    registry = MagicMock()
    registry.get_breaker.return_value = breaker
    manager = MagicMock()
    manager.retrievers._pool = {}
    session_manager = MagicMock()
    session_manager.get.return_value = None
    session_manager.get_messages.return_value = []
    stale = [{"doc_id": "stale-doc", "page": 1}]

    async def fake_stream(*args: Any, **kwargs: Any):
        yield {
            "event": "on_chain_stream",
            "metadata": {},
            "data": {
                "chunk": {
                    "generate": {
                        "response": "first pass",
                        "citations": stale,
                        "confidence": 0.9,
                    }
                }
            },
        }
        yield {
            "event": "on_custom_event",
            "name": "answer_replace",
            "metadata": {},
            "data": {
                "content": "regenerated final",
                "citations": replace_citations,
                "regenerated": "under_budget",
            },
        }

    breaker.call_async_stream = lambda *args, **kwargs: fake_stream()
    record = MagicMock()
    with ExitStack() as stack:
        stack.enter_context(patch("core.rag_core.SessionManager", session_manager))
        stack.enter_context(
            patch(
                "core.rag_core.prepare_query_config_or_build",
                AsyncMock(return_value={}),
            )
        )
        stack.enter_context(
            patch.object(rag, "_get_rag_engine", AsyncMock(return_value=engine))
        )
        stack.enter_context(
            patch("core.rag_core.get_circuit_breaker_registry", return_value=registry)
        )
        stack.enter_context(
            patch("core.rag_core.get_resource_manager", return_value=manager)
        )
        stack.enter_context(patch("core.rag_core.record_qa_turn", record))
        gen = await rag.astream("질문")
        _received = [item async for item in gen]

    _args, kwargs = record.call_args
    assert kwargs["citations"] == []


# ---------------------------------------------------------------------------
# F3: session-sequence state survives other sessions
# ---------------------------------------------------------------------------

_EVICT_SID = "round2-evict-session"
_EVICT_DOCS = [
    {
        "page_content": "shared chunk",
        "metadata": {"doc_id": "doc1", "page": 1, "file_hash": "h1"},
    }
]


@pytest.fixture(autouse=True)
def _reset_round2_registries() -> Any:
    with rp._registry_lock:
        rp._ACTIVE_PLANS.clear()
        rp._PREWARM_FUTURES.clear()
        rp._PREWARM_FILE_HASH.clear()
        rp._PREWARM_PLAN_HASH.clear()
        rp._PREWARM_TURN_HASH.clear()
        rp._PREWARM_TURN_FUTURE.clear()
        rp._PREWARM_TURN_SEQ.clear()
        rp._PREWARM_SESSION_SEQ.clear()
        rp._PREWARM_CALLBACK_ATTACHED.clear()
    rp._DOCS_SIG_CACHE.clear()
    SessionManager.reset_all_state(_EVICT_SID)
    SessionManager.init_session(_EVICT_SID)
    SessionManager.set("pdf_file_path", "dummy.pdf", session_id=_EVICT_SID)
    SessionManager.set("file_hash", "h1", session_id=_EVICT_SID)
    yield
    with rp._registry_lock:
        rp._ACTIVE_PLANS.clear()
        rp._PREWARM_FUTURES.clear()
        rp._PREWARM_FILE_HASH.clear()
        rp._PREWARM_PLAN_HASH.clear()
        rp._PREWARM_TURN_HASH.clear()
        rp._PREWARM_TURN_FUTURE.clear()
        rp._PREWARM_TURN_SEQ.clear()
        rp._PREWARM_SESSION_SEQ.clear()
        rp._PREWARM_CALLBACK_ATTACHED.clear()
    SessionManager.reset_all_state(_EVICT_SID)


def test_prewarm_session_supersession_survives_other_session_submissions() -> None:
    for msg_id in ("msgA", "msgB"):
        SessionManager.add_message(
            role="assistant",
            content="a",
            msg_type="general",
            msg_id=msg_id,
            thought="",
            documents=[],
            metrics={},
            citations=[],
            session_id=_EVICT_SID,
        )
    futures: list[Future[list[dict[str, Any]]]] = []

    def fake_submit(coro: Any) -> Future[list[dict[str, Any]]]:
        fut: Future[list[dict[str, Any]]] = Future()
        futures.append(fut)
        coro.close()
        return fut

    def ann(marker: str) -> dict[str, Any]:
        return {
            "page": 1,
            "x": 1.0,
            "y": 1.0,
            "width": 10.0,
            "height": 10.0,
            "marker": marker,
        }

    cits_a = [{"doc_id": "doc1", "page": 1, "section": "s", "text_span": "alpha"}]
    cits_b = [{"doc_id": "doc1", "page": 1, "section": "s", "text_span": "beta"}]
    with mock.patch("common.async_worker.AsyncWorker") as worker:
        worker.return_value.submit.side_effect = fake_submit
        rp.note_stream_references(_EVICT_SID, "msgA", _EVICT_DOCS, cits_a)
        rp.note_stream_references(_EVICT_SID, "msgB", _EVICT_DOCS, cits_b)
        stale, newer = futures[0], futures[1]
        # The state 64 further session submissions produce, then the
        # production eviction the next submit would run.
        with rp._registry_lock:
            for i in range(64):
                rp._PREWARM_SESSION_SEQ[f"other-session-{i}"] = 1000 + i
            rp._evict_if_needed_locked()
        newer.set_result([ann("B-newer")])
        stale.set_result([ann("A-stale")])

    raw = SessionManager.get("pdf_annotations", None, _EVICT_SID)
    anns = raw.get("annotations") if isinstance(raw, dict) else raw
    assert [a.get("marker") for a in anns or []] == ["B-newer"]
