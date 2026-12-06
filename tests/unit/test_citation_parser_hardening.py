"""Pin citation location/harvest behavior under adversarial LLM output.

Each case failed on HEAD d504d4e before the hardening fix and passes after:
a locator that loses the key at a colon chunk boundary, a flipped quote
parity letting nested/echoed decoy keys win, a scanner without string or
nesting state inside the citations array, and recovery harvesting past an
unclosed citations array.
"""

from __future__ import annotations

from core.graph._citation_keys import CitationsArrayKeyLocator
from core.graph._graph_core import _extract_partial_answer, _recover_citations
from core.graph._partial_citations import PartialCitationScanner


def test_locator_survives_chunk_ending_after_colon() -> None:
    blob = '{"final_answer": "x", "citations": [{"doc_id": 1}]}'
    locator = CitationsArrayKeyLocator()
    cut = blob.index(": [") + 1
    assert locator.find(blob[:cut]) is None
    assert locator.find(blob) == blob.rfind('"citations"')


def test_recovery_ignores_nested_decoy_after_unescaped_quote() -> None:
    blob = (
        '{"meta": {"citations": [{"doc_id": "nested", "anchor": "n"}]}, '
        '"final_answer": "He said "hello there", '
        '"citations": [{"doc_id": "real", "anchor": "a"}]}'
    )
    assert _recover_citations(blob) == [{"doc_id": "real", "anchor": "a"}]
    harvested = PartialCitationScanner().feed(blob)
    assert [item for _, item in harvested] == [{"doc_id": "real", "anchor": "a"}]


def test_recovery_ignores_echoed_decoy_in_trailing_note() -> None:
    blob = (
        '{"final_answer": "He said "hello there", '
        '"citations": [{"doc_id": "real", "anchor": "a"}], '
        '"note": "see, "citations": [{"doc_id": "fake", "anchor": "b"}] end"}'
    )
    assert _recover_citations(blob) == [{"doc_id": "real", "anchor": "a"}]


def test_scanner_skips_string_element_and_nested_array() -> None:
    with_bracket_in_string = '{"citations": ["a]b", {"doc_id": 1, "anchor": "real"}]}'
    harvested = PartialCitationScanner().feed(with_bracket_in_string)
    # Index is harvest order among citation objects (existing contract);
    # string elements do not consume an index.
    assert harvested == [(0, {"doc_id": 1, "anchor": "real"})]

    nested_array = '{"citations": [[{"doc_id": "d1", "anchor": "nested"}]]}'
    assert PartialCitationScanner().feed(nested_array) == []


def test_recovery_stops_at_trailing_field_when_array_unclosed() -> None:
    blob = (
        '{"final_answer":"ok","citations":[{"doc_id":"real","anchor":"a"}, '
        '"extra":{"doc_id":"d1","anchor":"b"}}'
    )
    assert _recover_citations(blob) == [{"doc_id": "real", "anchor": "a"}]


def test_extract_partial_answer_keeps_quoted_term_before_colon() -> None:
    blob = (
        '{"final_answer": "The term "foo": means X and more text here", '
        '"citations": []}'
    )
    assert _extract_partial_answer(blob) == 'The term "foo": means X and more text here'


def test_extract_partial_answer_decodes_standard_escapes() -> None:
    blob = (
        '{"final_answer": "line1\\nline2 \\u0041 \\t\\"q\\"", "citations": []} BROKEN'
    )
    assert _extract_partial_answer(blob) == 'line1\nline2 A \t"q"'
