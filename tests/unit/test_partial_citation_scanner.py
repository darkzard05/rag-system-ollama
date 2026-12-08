"""Unit tests for PartialCitationScanner (Phase 0 incremental citations)."""

from __future__ import annotations

from typing import Any

from core.graph._partial_citations import PartialCitationScanner

_CITE = '{"doc_id": 1, "text_span": "hello", "section": "s", "page": 1, "score": 0.9}'


def test_chunk_split_mid_object() -> None:
    scanner = PartialCitationScanner()
    blob = '{"final_answer": "x", "citations": [' + _CITE + "]}"
    cut = blob.index('"text_span"')
    assert scanner.feed(blob[:cut]) == []
    assert scanner.dead is False
    out = scanner.feed(blob)
    assert len(out) == 1
    assert out[0][0] == 0
    assert out[0][1]["doc_id"] == 1


def test_escapes_in_strings() -> None:
    scanner = PartialCitationScanner()
    cite = (
        '{"doc_id": "ab\\\\cd", "text_span": "say \\"hi\\" \\u0041", '
        '"section": "s", "page": 2, "score": 0.5}'
    )
    out = scanner.feed('{"citations": [' + cite + "]}")
    assert len(out) == 1
    assert out[0][1]["text_span"] == 'say "hi" A'
    assert out[0][1]["doc_id"] == "ab\\cd"


def test_malformed_object_stays_buffered() -> None:
    scanner = PartialCitationScanner()
    bad = '{"doc_id": 1,}'
    good = '{"doc_id": 2, "text_span": "t", "section": "", "page": 0, "score": 0.0}'
    out = scanner.feed('{"citations": [' + bad + ", " + good + "]}")
    assert len(out) == 1
    assert out[0][1]["doc_id"] == 2
    assert scanner.emitted == 1
    assert scanner.dead is False


def test_unclosed_array_no_harvest_no_dead() -> None:
    scanner = PartialCitationScanner()
    out = scanner.feed('{"citations": [{"doc_id": 1')
    assert out == []
    assert scanner.dead is False
    assert scanner.emitted == 0


def test_citations_before_final_answer_order() -> None:
    scanner = PartialCitationScanner()
    blob = '{"citations": [' + _CITE + '], "final_answer": "done"}'
    out = scanner.feed(blob)
    assert len(out) == 1
    assert out[0][1]["doc_id"] == 1


def test_word_citations_in_answer_does_not_hide_the_array() -> None:
    blob = (
        '{"final_answer": "Mentions "citations" in the appendix.", '
        + f'"citations": [{_CITE}]}}'
    )
    scanner = PartialCitationScanner()
    out = scanner.feed(blob)
    assert len(out) == 1
    assert out[0][1]["doc_id"] == 1


def test_attempt_reset_fresh_scanner() -> None:
    first = PartialCitationScanner()
    first.feed('{"citations": [' + _CITE + "]}")
    assert first.emitted == 1
    second = PartialCitationScanner()
    assert second.emitted == 0
    assert second.dead is False
    out = second.feed('{"citations": [' + _CITE + "]}")
    assert len(out) == 1
    assert out[0][0] == 0


def test_64kb_suicide_zero_harvest() -> None:
    scanner = PartialCitationScanner()
    blob = '{"citations": [' + (" " * (64 * 1024 + 16))
    assert scanner.feed(blob) == []
    assert scanner.dead is True
    assert scanner.feed(blob + _CITE + "]}") == []
    assert scanner.emitted == 0


def test_marker_split_across_chunks_recovers() -> None:
    blob = '{"final_answer": "x", "citations": [' + _CITE + "]}"
    for step in (1, 7, 13):
        scanner = PartialCitationScanner()
        acc = ""
        harvested = 0
        for i in range(0, len(blob), step):
            acc += blob[i : i + step]
            harvested += len(scanner.feed(acc))
        assert harvested == 1, f"step={step}"
        assert scanner.emitted == 1, f"step={step}"


def test_nested_citations_key_does_not_hide_top_level_array() -> None:
    scanner = PartialCitationScanner()
    blob = (
        '{"meta": {"citations": [{"doc_id": 0, "text_span": "fake"}]}, '
        f'"final_answer": "See [doc:real]", "citations": [{_CITE}]}}'
    )
    out = scanner.feed(blob)
    assert [(index, obj["doc_id"]) for index, obj in out] == [(0, 1)]
    assert scanner.emitted == 1


def test_unescaped_quote_and_brace_in_answer_do_not_hide_citations() -> None:
    blob = '{"final_answer": "See "x} here", "citations": [' + _CITE + "]}"
    for step in (len(blob), 7):
        scanner = PartialCitationScanner()
        accumulated = ""
        harvested: list[int] = []
        for start in range(0, len(blob), step):
            accumulated += blob[start : start + step]
            harvested.extend(obj["doc_id"] for _, obj in scanner.feed(accumulated))
        assert harvested == [1], f"step={step}"


_ECHO_PART1S = (
    '{"final_answer": "format is {"citations": [{"doc_id": "real-doc", "anchor": "fake-span"}]} end", ',
    '{"final_answer": "see notes, "citations": [{"doc_id": "real-doc", "anchor": "fake-span"}] more", ',
)
_REAL_TAIL = '"citations": [{"doc_id": "real-doc", "anchor": "real-span"}]}'


def test_streamed_echo_decoy_followed_by_comma_prose_does_not_lock() -> None:
    """A decoy array closed by ``,`` + prose must not lock 1-char streaming.

    The echoed token sits inside the answer string; its array is followed
    by ``, more`` prose, mimicking a next-field comma. Mid-stream the
    scanner must stay pending/invalid until a real continuation (next
    quoted key or root close) decides, so only the real citation emits.
    """
    blob = (
        '{"final_answer":"see "notes", "citations": '
        '[{"doc_id":"bbb","anchor":"beta body secret"}] , more",'
        '"citations":[{"doc_id":"aaa","anchor":"alpha"}]}'
    )
    scanner = PartialCitationScanner()
    harvested: list[Any] = []
    for i in range(1, len(blob) + 1):
        harvested.extend(obj for _, obj in scanner.feed(blob[:i]))

    assert [obj["doc_id"] for obj in harvested] == ["aaa"]


def test_incremental_echoed_citations_token_does_not_lock_scanner() -> None:
    """An echoed token streamed before the real key must not lock the scanner.

    The locator's sole-candidate fallback (for broken-JSON recovery) must
    not apply mid-stream: at feed 1 the echoed token is the only candidate,
    but the real root key arrives later and is the only authoritative one.
    """
    for part1 in _ECHO_PART1S:
        scanner = PartialCitationScanner()
        assert scanner.feed(part1) == []
        out = scanner.feed(part1 + _REAL_TAIL)
        assert [(index, obj["anchor"]) for index, obj in out] == [(0, "real-span")]
        assert scanner.emitted == 1


def test_unicode_escaped_citations_key_emits() -> None:
    """``"cit\\u0061tions"`` is the citations key once JSON-decoded."""
    blob = '{"cit\\u0061tions": [{"doc_id":"aaa","anchor":"alpha"}]}'
    for step in (len(blob), 1):
        scanner = PartialCitationScanner()
        harvested: list[Any] = []
        for i in range(0, len(blob), step):
            harvested.extend(obj for _, obj in scanner.feed(blob[: i + step]))
        assert [obj["doc_id"] for obj in harvested] == ["aaa"], f"step={step}"


def test_empty_duplicate_array_then_real_array_emits_real() -> None:
    """``"citations": [], "citations": [{...}]`` must not lose the real array.

    Chunk-split feeding locks onto the empty first array as soon as its
    continuation arrives; the scanner must keep seeking so the duplicate
    real key (the one whole-buffer parsing chooses) still emits.
    """
    blob = '{"citations": [], "citations": [{"doc_id":"aaa","anchor":"alpha"}]}'
    for step in (len(blob), 1, 5):
        scanner = PartialCitationScanner()
        harvested: list[Any] = []
        for i in range(0, len(blob), step):
            harvested.extend(obj for _, obj in scanner.feed(blob[: i + step]))
        assert [obj["doc_id"] for obj in harvested] == ["aaa"], f"step={step}"
