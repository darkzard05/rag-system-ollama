"""Malformed cached coordinates must not abort annotation extraction."""

from __future__ import annotations

from typing import Any

from common.utils import extract_annotations_from_docs


def test_short_coord_tuple_is_ignored_and_valid_words_highlighted() -> None:
    """A truncated cache entry must not raise or hide the valid highlight."""
    doc: dict[str, Any] = {
        "page_content": "Measured value",
        "metadata": {
            "doc_id": "d-malformed-coords",
            "page": 1,
            "word_coords": [
                (0.0, 0.0, 10.0),
                (100.0, 0.0, 110.0, 10.0, "Measured"),
                (111.0, 0.0, 125.0, 10.0, "value"),
            ],
        },
    }

    annotations = extract_annotations_from_docs([doc])

    assert annotations
    assert min(box["x"] for box in annotations) >= 100.0
