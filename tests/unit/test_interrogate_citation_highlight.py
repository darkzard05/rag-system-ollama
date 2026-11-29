"""Regressions for grounded-span highlighting and reference page coercion."""

from __future__ import annotations

from typing import Any

from common.utils import extract_annotations_from_docs
from ui.components.chat_references import ordered_reference_view


def test_grounded_span_drives_pdf_highlight() -> None:
    """The highlighted rects must cover the cited span, not leading text."""
    doc: dict[str, Any] = {
        "page_content": "Unrelated opening text measured 42 percent",
        "metadata": {
            "doc_id": "d1",
            "page": 1,
            "grounded_span": "measured 42 percent",
            "word_coords": [
                (0.0, 0.0, 10.0, 10.0, "Unrelated"),
                (11.0, 0.0, 20.0, 10.0, "opening"),
                (21.0, 0.0, 30.0, 10.0, "text"),
                (100.0, 0.0, 110.0, 10.0, "measured"),
                (111.0, 0.0, 120.0, 10.0, "42"),
                (121.0, 0.0, 135.0, 10.0, "percent"),
            ],
        },
    }

    annotations = extract_annotations_from_docs([doc])

    assert annotations
    assert min(box["x"] for box in annotations) >= 100.0


def test_mixed_page_citations_do_not_crash_reference_view() -> None:
    """A malformed page value must not break sorting against integer pages."""
    doc: dict[str, Any] = {
        "page_content": "Grounded sentence.",
        "metadata": {"doc_id": "d1", "page": 2},
    }
    citations = [
        {"doc_id": "d1", "page": "p. 4", "section": "S1"},
        {"doc_id": "d2", "page": 2, "section": "S2"},
    ]

    entries, _excerpts = ordered_reference_view([doc], citations)

    assert all(isinstance(entry["page"], int) for entry in entries)
