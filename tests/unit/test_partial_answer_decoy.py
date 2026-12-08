"""Broken-JSON recovery must not promote an echoed final_answer key.

Behavior under test: _extract_partial_answer returns the value of the
root object's real final_answer key, skipping echoed keys inside
earlier string values (raw prose or after a comma), and returns None
when only an echoed key exists.
"""

from core.graph._graph_core import _extract_partial_answer


def test_recovery_skips_raw_echo_in_earlier_field() -> None:
    blob = (
        '{"note": "see "final_answer": "RAWECHO" here", "final_answer": "REAL-ANSWER"}'
    )

    assert _extract_partial_answer(blob) == "REAL-ANSWER"


def test_recovery_skips_echo_in_citations_anchor() -> None:
    blob = (
        '{"citations": [{"doc_id": "x1", "anchor": "the "final_answer": "FAKE" token"}], '
        '"final_answer": "REAL-ANSWER", "confidence": 0.9'
    )

    assert _extract_partial_answer(blob) == "REAL-ANSWER"


def test_recovery_skips_comma_echo_inside_string() -> None:
    blob = '{"note": "a, "final_answer": "FAKE", b", "final_answer": "REAL"}'

    assert _extract_partial_answer(blob) == "REAL"


def test_recovery_returns_none_for_echo_only() -> None:
    blob = '{"note": "see "final_answer": "RAWECHO" here"}'

    assert _extract_partial_answer(blob) is None


def test_recovery_still_extracts_plain_valid_key() -> None:
    blob = '{"final_answer": "PLAIN", "confidence": 0.5}'

    assert _extract_partial_answer(blob) == "PLAIN"
