"""A malformed coordinate must not abort all highlight extraction."""

from __future__ import annotations

import math
from typing import Any

import pytest

from common.utils import extract_annotations_from_docs

_VALID = [
    (0.0, 0.0, 10.0, 10.0, "alpha"),
    (11.0, 0.0, 21.0, 10.0, "beta"),
    (22.0, 0.0, 32.0, 10.0, "gamma"),
]


@pytest.mark.parametrize(
    "bad",
    [
        (100.0, math.nan, 110.0, 10.0, "junk"),
        (100.0, math.inf, 110.0, 10.0, "junk"),
        (100.0, "nan", 110.0, 10.0, "junk"),
        (100.0, "inf", 110.0, 10.0, "junk"),
        (100, 10**400, 110, 10, "junk"),
    ],
)
def test_nonfinite_coord_is_dropped_and_valid_words_still_highlighted(
    bad: tuple[float, float, float, float, str],
) -> None:
    doc: dict[str, Any] = {
        "page_content": "alpha beta gamma junk",
        "metadata": {
            "doc_id": "d-nonfinite",
            "page": 1,
            "grounded_span": "alpha beta gamma junk",
            "word_coords": [*_VALID, bad],
        },
    }

    annotations = extract_annotations_from_docs([doc])

    assert annotations
    assert all(
        math.isfinite(box["x"])
        and math.isfinite(box["y"])
        and math.isfinite(box["width"])
        and math.isfinite(box["height"])
        for box in annotations
    )
