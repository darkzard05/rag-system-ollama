"""NaN confidence from the model must not break the schema fallback.

Behavior under test: _schema_fallback_answer preserves final_answer
and valid citations while mapping a NaN confidence to a schema-valid
value; genuinely out-of-range confidence still clamps to [0.0, 1.0].
A NaN confidence in a cached value is a cache miss, not a hit.
"""

import math

from core.graph._generate import _schema_fallback_answer
from core.graph._graph_core import (
    _QUERY_CACHE_VALUE_VERSION,
    _is_valid_query_cache_value,
)


def test_nan_confidence_fallback_preserves_answer() -> None:
    ans = _schema_fallback_answer(
        {
            "final_answer": "REAL",
            "confidence": float("nan"),
            "citations": [{"doc_id": "doc:1", "anchor": "evidence"}],
        }
    )

    assert ans.final_answer == "REAL"
    assert ans.confidence == 0.0
    assert len(ans.citations) == 1


def test_infinite_confidence_clamps_to_one() -> None:
    ans = _schema_fallback_answer({"final_answer": "x", "confidence": math.inf})

    assert ans.confidence == 1.0


def test_normal_confidence_preserved_and_clamped() -> None:
    assert (
        _schema_fallback_answer({"final_answer": "x", "confidence": 0.7}).confidence
        == 0.7
    )
    assert (
        _schema_fallback_answer({"final_answer": "x", "confidence": 1.7}).confidence
        == 1.0
    )
    assert (
        _schema_fallback_answer({"final_answer": "x", "confidence": -0.2}).confidence
        == 0.0
    )


def test_nan_confidence_cache_value_is_miss() -> None:
    cached = {
        "response": "cached answer",
        "confidence": float("nan"),
        "version": _QUERY_CACHE_VALUE_VERSION,
    }

    assert _is_valid_query_cache_value(cached, 0.85) is False
