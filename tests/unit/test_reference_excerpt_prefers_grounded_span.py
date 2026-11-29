"""A page excerpt must prefer a grounded span over the document fallback."""

from __future__ import annotations

from typing import Any

from ui.components.chat_references import ordered_reference_view


def _doc() -> list[Any]:
    return [
        {
            "page_content": "Unrelated opening paragraph. Grounded citation sentence.",
            "metadata": {
                "doc_id": "d1",
                "page": 3,
                "source": "report.pdf",
                "file_hash": "hash-excerpt",
            },
        }
    ]


def test_grounded_span_replaces_document_prefix_excerpt() -> None:
    citations = [
        {"doc_id": "d1", "page": 3, "section": "First", "text_span": ""},
        {
            "doc_id": "d1",
            "page": 3,
            "section": "Second",
            "text_span": "Grounded citation sentence.",
        },
    ]

    _entries, excerpts = ordered_reference_view(_doc(), citations)

    assert "Grounded citation sentence." in excerpts[3]
    assert "Unrelated opening paragraph." not in excerpts[3]


def test_whitespace_only_span_is_not_treated_as_grounded() -> None:
    citations = [
        {
            "doc_id": "d1",
            "page": 3,
            "section": "First",
            "text_span": "   ",
        }
    ]

    _entries, excerpts = ordered_reference_view(_doc(), citations)

    assert "Unrelated opening paragraph." in excerpts[3]
    assert excerpts[3].strip() != ""
