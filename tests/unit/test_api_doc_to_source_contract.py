"""API source serialization and stream-shaping robustness contracts.

- ``sources`` entries must carry the stable ``doc_id`` (and section) so a
  client can join them with ``citations[].doc_id`` without guessing by page.
- Dict-shaped documents serialize like Document objects.
- Malformed ``citations_add`` payloads and negative merge indexes must
  not crash or silently corrupt the stream.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from langchain_core.documents import Document

from api._deps import _doc_to_source, _is_source_document
from api.stream_pipeline import chunk_to_stream_events
from common.utils import doc_stable_id
from ui.components.streaming_core import merge_citations_add


def test_source_carries_doc_id_and_section_for_join() -> None:
    doc = Document(
        page_content="alpha body",
        metadata={
            "doc_id": "doc-a",
            "page": 3,
            "current_section": "Retrieval",
            "file_hash": "h1",
        },
    )
    source = _doc_to_source(doc)
    assert source["doc_id"] == doc_stable_id(doc) == "doc-a"
    assert source["section"] == "Retrieval"
    assert source["page"] == 3


def test_source_accepts_dict_document() -> None:
    doc = {
        "page_content": "dict body",
        "metadata": {"doc_id": "doc-d", "page": 2},
    }
    source = _doc_to_source(doc)
    assert source["content"] == "dict body"
    assert source["doc_id"] == "doc-d"
    assert source["page"] == 2


def test_is_source_document_accepts_only_document_shaped_items() -> None:
    """3b14954: scalar/None/page_content 없는 dict는 문서가 아니다.

    pre-fix(3b14954^): 이 오너 자체가 없어 호출부가 무방비로 직렬화했다.
    """
    assert _is_source_document(Document(page_content="a", metadata={"page": 1})) is True
    assert _is_source_document({"page_content": "b", "metadata": {"page": 2}}) is True
    assert _is_source_document({"metadata": {"page": 2}}) is False
    assert _is_source_document(None) is False
    assert _is_source_document(5) is False
    assert _is_source_document("") is False
    assert _is_source_document(SimpleNamespace(page=1)) is False


def test_sse_sources_event_drops_non_document_items() -> None:
    """3b14954: SSE sources 경로는 Document 형태 항목만 와이어에 보낸다.

    pre-fix(3b14954^): 필터 없이 전부 _doc_to_source로 직렬화되어
    None/scalar가 빈 zero-id 소스로 위조된다 (5항목).
    """
    from api.routes_chat import chunk_to_sse_entries

    chunk = SimpleNamespace(
        content="hi",
        metadata={
            "documents": [
                Document(page_content="alpha", metadata={"page": 1}),
                None,
                5,
                {"metadata": {"page": 2}},
                {"page_content": "dict body", "metadata": {"page": 3}},
            ]
        },
    )
    entries, _counter = chunk_to_sse_entries(chunk, 0)
    sources = [payload for event_type, payload, _ in entries if event_type == "sources"]
    assert len(sources) == 1
    docs = sources[0]["documents"]
    assert len(docs) == 2
    assert docs[0]["content"] == "alpha"
    assert docs[1]["content"] == "dict body"


@pytest.mark.asyncio
async def test_query_rag_drops_non_document_sources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """3b14954: 쿼리 경로(sources 구성)도 Document 형태 항목만 보존한다."""
    from api import routes_chat
    from api.schemas import QueryRequest

    fake_doc = Document(page_content="alpha", metadata={"page": 1})
    aquery_result = {
        "response": "ok",
        "relevant_docs": [
            fake_doc,
            None,
            5,
            {"metadata": {"page": 2}},
            {"page_content": "dict body", "metadata": {"page": 3}},
        ],
    }

    class _FakeRAGSystem:
        def __init__(self, session_id: str | None = None) -> None:
            self.session_id = session_id

        async def aquery(self, query: str, model_name: str | None = None) -> dict:
            return aquery_result

    fake_srv = SimpleNamespace(RAGSystem=_FakeRAGSystem)
    monkeypatch.setattr(routes_chat, "_app_server_module", lambda: fake_srv)
    monkeypatch.setattr(
        routes_chat,
        "_prepare_query_session",
        lambda srv, req, uid, ctx: ("sid", "file"),
    )

    resp = await routes_chat.query_rag(
        QueryRequest(query="q"), user_id="u", _session_ctx="sid"
    )

    assert len(resp.sources) == 2
    assert resp.sources[0]["content"] == "alpha"
    assert resp.sources[1]["content"] == "dict body"


def test_source_suffix_only_when_truncated() -> None:
    short = Document(page_content="short", metadata={"page": 1})
    assert _doc_to_source(short, max_chars=200, suffix="...")["content"] == "short"

    long_doc = Document(page_content="x" * 300, metadata={"page": 1})
    content = _doc_to_source(long_doc, max_chars=200, suffix="...")["content"]
    assert content == "x" * 200 + "..."


def test_malformed_citations_add_does_not_crash_stream_events() -> None:
    chunk = SimpleNamespace(citations_add="oops", content="hi")
    events = chunk_to_stream_events(chunk)
    assert [e.type for e in events] == ["message"]

    good = SimpleNamespace(
        citations_add={"items": [{"doc_id": "d1"}], "base_index": 0, "arr_len": 1}
    )
    events = chunk_to_stream_events(good)
    assert [e.type for e in events] == ["citations_add"]


def test_merge_citations_add_negative_base_index_drops_batch() -> None:
    """A negative base_index is a malformed batch: drop it, keep existing."""
    empty = merge_citations_add([], items=[{"doc_id": "a"}], base_index=-1, arr_len=1)
    assert empty == []

    merged = merge_citations_add(
        [{"doc_id": "a"}, {"doc_id": "b"}],
        items=[{"doc_id": "c"}],
        base_index=-1,
        arr_len=3,
    )
    assert merged == [{"doc_id": "a"}, {"doc_id": "b"}]


def test_merge_citations_add_payload_invalid_base_preserves_existing() -> None:
    """Invalid base_index drops the batch instead of overwriting at index 0."""
    from ui.components.streaming_core import _merge_citations_add_payload

    for bad_base in (None, "x", "1", 1.5, True, {"bad": 1}):
        merged, _attempt = _merge_citations_add_payload(
            [{"doc_id": "keep"}],
            {"items": [{"doc_id": "new"}], "base_index": bad_base, "arr_len": "x"},
            None,
            None,
        )
        assert merged == [{"doc_id": "keep"}], bad_base


def test_merge_citations_add_payload_malformed_fields_do_not_crash() -> None:
    """Non-int base_index and non-list items degrade to a safe no-op merge."""
    from ui.components.streaming_core import _merge_citations_add_payload

    existing = [{"doc_id": "keep"}]
    for payload in (
        {"items": [], "base_index": "x", "arr_len": 0},
        {"items": 5, "base_index": 0, "arr_len": 0},
        {"items": True, "base_index": 0, "arr_len": 0},
        {"items": [], "base_index": {"bad": 1}, "arr_len": 0},
    ):
        merged, _attempt = _merge_citations_add_payload(
            list(existing), payload, None, payload.get("attempt")
        )
        assert isinstance(merged, list)

    merged, _attempt = _merge_citations_add_payload(
        list(existing),
        {"items": [{"doc_id": "new"}], "base_index": 1, "arr_len": 5},
        None,
        None,
    )
    assert merged == [{"doc_id": "keep"}, {"doc_id": "new"}]


def test_merge_citations_add_tolerates_unhashable_page_and_section() -> None:
    """Dedupe keys must canonicalize page/section instead of hashing raw values."""
    for bad_cit in (
        {"doc_id": "d", "page": [], "section": "s"},
        {"doc_id": "d", "page": {}, "section": "s"},
        {"doc_id": "d", "page": 1, "section": []},
        {"doc_id": "d", "page": 1, "section": {"x": 1}},
    ):
        merged = merge_citations_add([], items=[bad_cit], base_index=0, arr_len=99)
        assert len(merged) == 1


def test_merge_citations_add_filters_non_dict_items() -> None:
    merged = merge_citations_add(
        [],
        items=[{"doc_id": "a"}, "oops", None],  # type: ignore[list-item]
        base_index=0,
        arr_len=3,
    )
    assert merged == [{"doc_id": "a"}]
