"""Non-ASCII digit tokens must be dropped, not crash citation normalization."""

from __future__ import annotations

from langchain_core.documents import Document

from core.graph._generate import _filter_stream_cite_items, _normalize_citations

_DOCS = [
    Document(page_content="alpha body", metadata={"doc_id": "aaa111"}),
    Document(page_content="beta body", metadata={"doc_id": "bbb222"}),
]


def test_superscript_digit_is_dropped_instead_of_raising() -> None:
    out = _normalize_citations([{"doc_id": "²", "anchor": "kw"}], _DOCS)
    assert out == []


def test_circled_digit_is_dropped_on_the_streaming_path() -> None:
    out = _filter_stream_cite_items([{"doc_id": "①", "anchor": "kw"}], _DOCS)
    assert out == []
