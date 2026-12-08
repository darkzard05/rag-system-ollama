"""Decoy citations arrays inside prose must never win over the real key.

Each shape below fabricated or streamed a fake citation at the pre-fix
head: an unescaped quote in ``final_answer`` resynced the locator's string
tracking, the echoed ``"citations": [`` then looked like a root key, and
the sole-candidate fallback / first-array scan promoted whatever array
remained when no valid key existed.
"""

from __future__ import annotations

import pytest

from core.graph._citation_keys import CITATIONS_KEY, find_citations_array_key
from core.graph._graph_core import _recover_citations
from core.graph._partial_citations import PartialCitationScanner

_REAL = [{"doc_id": "real", "anchor": "a"}]

# (a) Real array first, resync decoy inside the later answer string.
_BLOB_A = (
    '{"citations": [{"doc_id": "real", "anchor": "a"}], '
    '"final_answer": "He said "hi", "citations": [{"doc_id": "fake", "anchor": "b"}] done"}'
)
# Answer-first variant of the same resync decoy.
_BLOB_A2 = (
    '{"final_answer": "He said "hi", "citations": [{"doc_id": "fake", "anchor": "b"}] done", '
    '"citations": [{"doc_id": "real", "anchor": "a"}]}'
)
# (b) Answer-first decoy whose fake array completes before the real key.
_BLOB_B = (
    '{"final_answer": "He said "wait, "citations": [{"doc_id": "fake", "anchor": "x"}] end", '
    '"citations": [{"doc_id": "real", "anchor": "y"}]}'
)
_BLOB_B_PART1 = '{"final_answer": "He said "wait, "citations": [{"doc_id": "fake", "anchor": "x"}] end", '


def _scan_ids(blob: str) -> list[object]:
    return [obj.get("doc_id") for _, obj in PartialCitationScanner().feed(blob)]


def _scan_ids_charwise(blob: str) -> list[object]:
    scanner = PartialCitationScanner()
    out: list[object] = []
    for cut in range(1, len(blob) + 1):
        out.extend(obj.get("doc_id") for _, obj in scanner.feed(blob[:cut]))
    return out


def test_resync_decoy_after_real_array_loses_everywhere() -> None:
    assert find_citations_array_key(_BLOB_A) == _BLOB_A.find(CITATIONS_KEY)
    assert _recover_citations(_BLOB_A) == _REAL
    assert _scan_ids(_BLOB_A) == ["real"]
    assert _scan_ids_charwise(_BLOB_A) == ["real"]


def test_resync_decoy_before_real_array_loses() -> None:
    assert find_citations_array_key(_BLOB_A2) == _BLOB_A2.rfind(CITATIONS_KEY)
    assert _recover_citations(_BLOB_A2) == _REAL


def test_answer_first_decoy_does_not_lock_scanner_incrementally() -> None:
    scanner = PartialCitationScanner()
    assert scanner.feed(_BLOB_B_PART1) == []
    out = scanner.feed(_BLOB_B)
    assert [obj.get("doc_id") for _, obj in out] == ["real"]
    assert _scan_ids_charwise(_BLOB_B) == ["real"]
    assert _recover_citations(_BLOB_B) == [{"doc_id": "real", "anchor": "y"}]


_NO_KEY_BLOBS = [
    '{"final_answer": "x", "meta": [{"doc_id": "fake", "anchor": "a"}]}',
    '{"final_answer": "x", "meta": {"items": [{"doc_id": "fake", "anchor": "a"}]}}',
    '[{"doc_id": "fake", "anchor": "a"}]',
    '{"final_answer": "hello "citations" stuff", "meta": [{"doc_id": "fake"}]',
    '{"final_answer": "see, "citations": [{"doc_id": "fake", "anchor": "x"}]"}',
    '{"final_answer": "format is {"citations": [{"doc_id": "fake", "anchor": "x"}]}."}',
    '{"final_answer": "see, "citations": [{"doc_id": "fake", "anchor": "x"}] end", BROKEN}',
    '{"final_answer": "see, "citations": [{"doc_id": "fake", "anchor": "b"}] end"}',
    '{"final_answer": "x", "meta": [{"doc_id": "fake", "anchor": "a"}], BROKEN}',
]


@pytest.mark.parametrize("blob", _NO_KEY_BLOBS)
def test_no_valid_citations_key_recovers_nothing(blob: str) -> None:
    assert _recover_citations(blob) == []


_TRAILING_BLOBS = [
    '{"final_answer": "ok", "citations": [{"doc_id": "real", "anchor": "a"}]} '
    '{"citations": [{"doc_id": "fake", "anchor": "b"}]}',
    '{"final_answer": "ok", "citations": [{"doc_id": "real", "anchor": "a"}]} '
    '[{"citations": [{"doc_id": "fake", "anchor": "b"}]}]',
    '{"final_answer": "ok", "citations": [{"doc_id": "real", "anchor": "a"}], BROKEN} '
    '{"citations": [{"doc_id": "fake", "anchor": "b"}]}',
]


@pytest.mark.parametrize("blob", _TRAILING_BLOBS)
def test_trailing_object_after_root_does_not_win(blob: str) -> None:
    assert find_citations_array_key(blob) == blob.find(CITATIONS_KEY)
    assert _recover_citations(blob) == _REAL


def test_duplicate_root_keys_still_choose_the_last() -> None:
    blob = (
        '{"citations": [{"doc_id": "first", "anchor": "1"}], '
        '"citations": [{"doc_id": "second", "anchor": "2"}]}'
    )
    assert find_citations_array_key(blob) == blob.rfind(CITATIONS_KEY)
    assert _recover_citations(blob) == [{"doc_id": "second", "anchor": "2"}]


def test_truncated_real_array_still_recovers_complete_items() -> None:
    blob = (
        '{"final_answer": "ok", "citations": ['
        '{"doc_id": "real", "anchor": "a"}, {"doc_id": "real2", "anch'
    )
    assert _recover_citations(blob) == _REAL


def test_real_array_at_eof_without_root_close_recovers() -> None:
    blob = '{"citations": [{"doc_id": "real", "anchor": "a"}]'
    assert _recover_citations(blob) == _REAL
