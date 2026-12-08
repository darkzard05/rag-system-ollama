"""API source serialization and stream-shaping robustness contracts.

- ``sources`` entries must carry the stable ``doc_id`` (and section) so a
  client can join them with ``citations[].doc_id`` without guessing by page.
- Dict-shaped documents serialize like Document objects.
- Malformed ``citations_add`` payloads and negative merge indexes must
  not crash or silently corrupt the stream.
"""

from __future__ import annotations

from types import SimpleNamespace

from langchain_core.documents import Document

from api._deps import _doc_to_source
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
