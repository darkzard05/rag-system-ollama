"""Highlight boxes must follow the cited span on the page that contains it."""

from __future__ import annotations

from typing import Any

from common.utils import extract_annotations_from_docs


def _word(x: float, y: float, text: str) -> tuple[float, float, float, float, str]:
    return (x, y, x + 20.0, y + 10.0, text)


def test_span_on_one_page_does_not_paint_another_page() -> None:
    doc: dict[str, Any] = {
        "page_content": "alpha beta gamma",
        "metadata": {
            "doc_id": "d-cross-page",
            "page": 1,
            "page_coords": {
                1: [
                    _word(0.0, 100.0, "alpha"),
                    _word(21.0, 100.0, "beta"),
                    _word(42.0, 100.0, "gamma"),
                ],
                2: [
                    _word(0.0, 200.0, "alpha"),
                    _word(21.0, 200.0, "other"),
                    _word(42.0, 200.0, "words"),
                ],
            },
            "grounded_span": "alpha beta gamma",
        },
    }

    annotations = extract_annotations_from_docs([doc])

    assert {a["page"] for a in annotations} == {1}


def test_verbatim_punctuated_words_are_highlighted() -> None:
    """Content and PDF words must be tokenized the same way."""
    doc: dict[str, Any] = {
        "page_content": "image-text alignment",
        "metadata": {
            "doc_id": "d-punctuation",
            "page": 1,
            "word_coords": [
                _word(0.0, 0.0, "image-text"),
                _word(21.0, 0.0, "alignment"),
                _word(100.0, 100.0, "unrelated"),
            ],
            "grounded_span": "image-text alignment",
        },
    }

    annotations = extract_annotations_from_docs([doc])

    assert annotations
    assert max(a["x"] + a["width"] for a in annotations) >= 41.0
    assert all(a["x"] < 100.0 for a in annotations)
