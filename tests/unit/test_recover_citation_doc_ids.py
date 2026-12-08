"""Truncated JSON recovery must keep arbitrary document ids intact."""

from __future__ import annotations

from core.graph._graph_core import _recover_citations


def test_recover_citation_keeps_hyphens_and_underscores() -> None:
    """A stable id with punctuation survives a broken JSON tail."""
    blob = (
        '{"final_answer": "답변", "citations": ['
        '{"doc_id": "abc-123_chunk_4", "anchor": "핵심 근거"}'
    )

    assert _recover_citations(blob) == [
        {"doc_id": "abc-123_chunk_4", "anchor": "핵심 근거"}
    ]


def test_recover_citation_still_handles_hex_and_numeric_ids() -> None:
    """Existing short ids keep their current recovery behavior."""
    hex_blob = '{"citations": [{"doc_id": "8f3a1c2d7b4e", "anchor": "수치"}]'
    numeric_blob = '{"citations": [{"doc_id": 3, "anchor": "수치"}]'

    assert _recover_citations(hex_blob) == [
        {"doc_id": "8f3a1c2d7b4e", "anchor": "수치"}
    ]
    assert _recover_citations(numeric_blob) == [{"doc_id": "3", "anchor": "수치"}]


def test_recover_citation_ignores_nested_meta_doc_id() -> None:
    """A doc_id nested inside a citation object's meta is not a citation."""
    blob = (
        '{"citations": [{"meta": {"doc_id": "bbb", "anchor": "beta body secret"}, '
        '"doc_id": "aaa", "anchor": "alpha"}'
    )

    assert _recover_citations(blob) == [{"doc_id": "aaa", "anchor": "alpha"}]


def test_recover_citation_keeps_anchor_before_doc_id() -> None:
    """Field order inside a citation object must not lose the anchor."""
    blob = '{"citations": [{"anchor": "alpha", "doc_id": "aaa"}'

    assert _recover_citations(blob) == [{"doc_id": "aaa", "anchor": "alpha"}]


def test_recover_citation_accepts_text_span_alias() -> None:
    """The text_span alias the normal path coerces to anchor recovers too."""
    blob = '{"citations": [{"doc_id": "aaa", "text_span": "alpha"}'

    assert _recover_citations(blob) == [{"doc_id": "aaa", "anchor": "alpha"}]


def test_recover_citation_decodes_unicode_escaped_doc_id() -> None:
    """A \\uXXXX escape inside a quoted doc_id decodes to the real id."""
    blob = r'{"citations": [{"doc_id": "aa\u0061", "anchor": "alpha"}'

    assert _recover_citations(blob) == [{"doc_id": "aaa", "anchor": "alpha"}]


def test_recover_citation_unicode_escaped_key() -> None:
    """A \\uXXXX escape inside the citations key itself still locates it."""
    blob = r'{"cit\u0061tions": [{"doc_id": "aaa", "anchor": "alpha"}'

    assert _recover_citations(blob) == [{"doc_id": "aaa", "anchor": "alpha"}]
