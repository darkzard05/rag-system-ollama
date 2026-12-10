"""Highlight boxes must follow the cited span on the page that contains it."""

from __future__ import annotations

import contextlib
import importlib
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


def test_cross_page_chunk_paints_tail_and_head() -> None:
    """A chunk spanning the page boundary paints its tail and head parts."""
    tail = ["ct0", "ct1", "ct2", "ct3", "ct4", "ct5"]
    head = ["ch0", "ch1", "ch2", "ch3", "ch4", "ch5"]
    page1 = [_word(float(i * 22), 100.0, f"pf{i}") for i in range(20)] + [
        _word(float(440 + i * 22), 200.0, w) for i, w in enumerate(tail)
    ]
    page2 = [_word(float(i * 22), 100.0, w) for i, w in enumerate(head)] + [
        _word(float(132 + i * 22), 200.0, f"sf{i}") for i in range(20)
    ]
    doc: dict[str, Any] = {
        "page_content": " ".join(tail + head),
        "metadata": {
            "doc_id": "d-cross",
            "page": 1,
            "pages": [1, 2],
            "page_coords": {1: page1, 2: page2},
        },
    }

    annotations = extract_annotations_from_docs([doc])

    assert {a["page"] for a in annotations} == {1, 2}
    p1 = [a for a in annotations if a["page"] == 1]
    p2 = [a for a in annotations if a["page"] == 2]
    assert min(a["x"] for a in p1) == 440.0
    assert max(a["x"] + a["width"] for a in p2) <= 132.0


def test_exact_later_occurrence_beats_partial_earlier() -> None:
    """An 80%-matching earlier phrase must not shadow a later exact match."""
    toks = [f"w{i}" for i in range(20)]
    partial = toks[:16] + ["x16", "x17", "x18", "x19"]
    words = [_word(float(i * 22), 100.0, w) for i, w in enumerate(partial)]
    words += [_word(float(440 + i * 22), 200.0, f"f{i}") for i in range(10)]
    words += [_word(float(660 + i * 22), 300.0, w) for i, w in enumerate(toks)]
    doc: dict[str, Any] = {
        "page_content": " ".join(toks),
        "metadata": {
            "doc_id": "d-early",
            "page": 1,
            "word_coords": words,
        },
    }

    annotations = extract_annotations_from_docs([doc])

    assert annotations
    assert min(a["x"] for a in annotations) == 660.0


def test_short_span_requires_every_token() -> None:
    """A two-token span matching only its first token paints nothing."""
    doc: dict[str, Any] = {
        "page_content": "alpha beta",
        "metadata": {
            "doc_id": "d-short",
            "page": 1,
            "page_coords": {
                1: [
                    _word(0.0, 100.0, "alpha"),
                    _word(66.0, 100.0, "zeta"),
                ]
            },
            "grounded_span": "alpha beta",
        },
    }

    assert extract_annotations_from_docs([doc]) == []


def test_scattered_single_words_without_sequence_paint_nothing() -> None:
    """Loose fallback needs a shared word pair, not isolated common words."""
    content = (
        "zebra alpha bravo charlie delta echo foxtrot golf hotel india "
        "quantum juliet kilo lima mike november oscar papa quebec romeo"
    )
    doc: dict[str, Any] = {
        "page_content": content,
        "metadata": {
            "doc_id": "d-scatter",
            "page": 1,
            "word_coords": [
                _word(0.0, 100.0, "zebra"),
                _word(22.0, 100.0, "one"),
                _word(44.0, 100.0, "two"),
                _word(66.0, 100.0, "three"),
                _word(0.0, 120.0, "quantum"),
                _word(22.0, 120.0, "four"),
                _word(44.0, 120.0, "five"),
                _word(66.0, 120.0, "six"),
            ],
        },
    }

    assert extract_annotations_from_docs([doc]) == []


def test_dict_shaped_coords_paint() -> None:
    """Legacy dict coord entries (cache passthrough) still produce boxes."""
    doc: dict[str, Any] = {
        "page_content": "alpha beta",
        "metadata": {
            "doc_id": "d-dict",
            "page": 1,
            "word_coords": [
                {"x0": 0.0, "y0": 100.0, "x1": 18.0, "y1": 110.0, "word": "alpha"},
                {"x0": 22.0, "y0": 100.0, "x1": 40.0, "y1": 110.0, "word": "beta"},
            ],
        },
    }

    annotations = extract_annotations_from_docs([doc])

    assert annotations
    assert max(a["x"] + a["width"] for a in annotations) >= 40.0


def test_grounded_table_sentence_paints_only_its_own_line(tmp_path: Any) -> None:
    """A grounded span starting with "Table 1" is searched, not filtered out.

    The sentence-shape filters used for whole-chunk search drop table
    captions; for an explicit grounded span that dropped the cited line
    and fell back to painting the chunk's other sentences instead.
    """
    import pymupdf as fitz

    s1 = "Table 1 shows revenue growth across regions in detail"
    s2 = "The quarterly summary describes stable operations across all regions"
    s3 = "Additional commentary discusses hiring plans for the coming year"
    pdf_path = tmp_path / "grounded.pdf"
    pdf = fitz.open()
    page = pdf.new_page()
    page.insert_text((72, 72), s1)
    page.insert_text((72, 108), s2)
    page.insert_text((72, 156), s3)
    pdf.save(str(pdf_path))
    pdf.close()
    doc: dict[str, Any] = {
        "page_content": f"{s1}. {s2}. {s3}.",
        "metadata": {
            "doc_id": "d-grounded-table",
            "page": 1,
            "file_path": str(pdf_path),
            "grounded_span": s1,
        },
    }

    annotations = extract_annotations_from_docs([doc])

    assert annotations, "grounded table sentence must be searched and painted"
    assert all(a["y"] < 90 for a in annotations), annotations


def test_head_continuation_beats_weak_tail_repeat() -> None:
    """A repeated 2-token tail must not shadow the 18-token head continuation."""
    head = [f"ch{i}" for i in range(18)]
    coords = [_word(float(i * 22), 100.0, w) for i, w in enumerate(head)]
    coords += [_word(float(i * 22), 300.0, f"pf{i}") for i in range(20)]
    coords += [_word(0.0, 900.0, "ct0"), _word(22.0, 900.0, "ct1")]
    doc: dict[str, Any] = {
        "page_content": "ct0 ct1 " + " ".join(head),
        "metadata": {"doc_id": "d-head-win", "page": 2, "page_coords": {2: coords}},
    }

    annotations = extract_annotations_from_docs([doc])

    assert annotations
    assert all(a["y"] < 200 for a in annotations)
    assert max(a["x"] + a["width"] for a in annotations) >= 394.0


def test_head_continuation_after_running_header() -> None:
    """Continuation after a 5-token running header paints only the continuation."""
    header = ["hdr0", "hdr1", "hdr2", "hdr3", "hdr4"]
    head = [f"ch{i}" for i in range(18)]
    words = header + head
    coords = [_word(float(i * 22), 100.0, w) for i, w in enumerate(words)]
    doc: dict[str, Any] = {
        "page_content": "ct0 ct1 ct2 ct3 ct4 ct5 " + " ".join(head),
        "metadata": {"doc_id": "d-header", "page": 2, "page_coords": {2: coords}},
    }

    annotations = extract_annotations_from_docs([doc])

    assert annotations
    assert min(a["x"] for a in annotations) >= 110.0


def test_three_token_span_requires_every_token() -> None:
    """A 3-token grounded span matching only 2 tokens paints nothing."""
    doc: dict[str, Any] = {
        "page_content": "alpha beta gamma",
        "metadata": {
            "doc_id": "d-short3",
            "page": 1,
            "page_coords": {
                1: [
                    _word(0.0, 100.0, "alpha"),
                    _word(22.0, 100.0, "beta"),
                    _word(44.0, 100.0, "delta"),
                ]
            },
            "grounded_span": "alpha beta gamma",
        },
    }

    assert extract_annotations_from_docs([doc]) == []


def test_grounded_abbreviation_span_paints_only_its_line(tmp_path: Any) -> None:
    """Abbreviation fragments ("u", "s") must not search-paint unrelated lines."""
    import pymupdf as fitz

    pdf_path = tmp_path / "abbrev.pdf"
    pdf = fitz.open()
    page = pdf.new_page()
    page.insert_text((72, 72), "U.S. revenue grew sharply during the quarter")
    page.insert_text((72, 108), "US markets rallied after the announcement today")
    page.insert_text((72, 144), "A survey of households was published on Tuesday")
    page.insert_text((72, 180), "S and P futures moved modestly at the open")
    pdf.save(str(pdf_path))
    pdf.close()
    doc: dict[str, Any] = {
        "page_content": (
            "The report begins. U.S. revenue grew sharply during the quarter. "
            "More follows here."
        ),
        "metadata": {
            "doc_id": "d-abbrev",
            "page": 1,
            "file_path": str(pdf_path),
            "grounded_span": "U.S. revenue grew sharply during the quarter",
        },
    }

    annotations = extract_annotations_from_docs([doc])

    assert annotations
    assert all(a["y"] < 90 for a in annotations)


def test_grounded_prefix_collision_paints_only_cited_line(tmp_path: Any) -> None:
    """Lines sharing a long prefix must not both paint for one grounded span."""
    import pymupdf as fitz

    prefix = "The committee approved the annual budget"
    wrong = prefix + " proposal for roads"
    cited = prefix + " proposal for schools in the region"
    pdf_path = tmp_path / "prefix.pdf"
    pdf = fitz.open()
    page = pdf.new_page()
    page.insert_text((72, 72), wrong)
    page.insert_text((72, 108), cited)
    page.insert_text((72, 144), "Unrelated closing remarks about the weather today")
    pdf.save(str(pdf_path))
    pdf.close()
    doc: dict[str, Any] = {
        "page_content": f"{wrong}. {cited}.",
        "metadata": {
            "doc_id": "d-prefix",
            "page": 1,
            "file_path": str(pdf_path),
            "grounded_span": cited,
        },
    }

    annotations = extract_annotations_from_docs([doc])

    assert annotations
    assert all(a["y"] > 90 for a in annotations)


def _isolated_coord_cache(tmp_path: Any, monkeypatch: Any) -> Any:
    """격리된 임시 coord_cache DB를 연결하고 cache 싱글턴을 반환한다."""
    import asyncio

    from cache.coord_cache import coord_cache

    db_dir = tmp_path / "coord_cache"
    db_dir.mkdir()
    mod = importlib.import_module("cache.coord_cache")
    with contextlib.suppress(Exception):
        asyncio.run(coord_cache.close())
    coord_cache._conn = None
    coord_cache._schema_ready = False
    coord_cache._conn_healthy = False
    monkeypatch.setattr(mod, "COORD_CACHE_DIR", db_dir)
    monkeypatch.setattr(mod, "COORD_CACHE_DB", db_dir / "coords.db")
    return coord_cache


def _close_coord_cache(coord_cache: Any) -> None:
    import asyncio

    with contextlib.suppress(Exception):
        asyncio.run(coord_cache.close())


def test_persisted_multipage_doc_rehydrates_page_coords_from_cache(
    tmp_path: Any, monkeypatch: Any
) -> None:
    """영속화(lean)로 page_coords가 제거된 다중 페이지 문서도 양 페이지를 칠한다."""
    coord_cache = _isolated_coord_cache(tmp_path, monkeypatch)
    try:
        file_hash = "hash-lean-rehydrate"
        words = [_word(0.0, 100.0, "alpha"), _word(21.0, 100.0, "beta")]
        coord_cache.save_coords_sync(file_hash, 1, words)
        coord_cache.save_coords_sync(file_hash, 2, words)
        pdf_file = tmp_path / "report.pdf"
        pdf_file.touch()
        doc: dict[str, Any] = {
            "page_content": "alpha beta",
            "metadata": {
                "doc_id": "d-lean",
                "page": 1,
                "pages": [1, 2],
                "file_hash": file_hash,
                "file_path": str(pdf_file),
            },
        }

        annotations = extract_annotations_from_docs([doc])

        assert {a["page"] for a in annotations} == {1, 2}
    finally:
        _close_coord_cache(coord_cache)


def test_hyphen_split_pdf_words_paint_joined_sentence() -> None:
    """PDF coords split "capable" as "ca-" + "pable" at a line break while
    chunk text keeps it whole; positional alignment must not collapse."""
    doc: dict[str, Any] = {
        "page_content": "We also show capable results now",
        "metadata": {
            "doc_id": "d-hyphen-split",
            "page": 1,
            "page_coords": {
                1: [
                    _word(0.0, 100.0, "We"),
                    _word(22.0, 100.0, "also"),
                    _word(44.0, 100.0, "show"),
                    _word(66.0, 100.0, "ca-"),
                    _word(88.0, 100.0, "pable"),
                    _word(110.0, 100.0, "results"),
                    _word(132.0, 100.0, "now"),
                ]
            },
            "grounded_span": "We also show capable results now",
        },
    }

    annotations = extract_annotations_from_docs([doc])

    assert annotations
    assert max(a["x"] + a["width"] for a in annotations) >= 152.0


def test_markup_glued_span_tokens_paint() -> None:
    """Chunk table markup glues tokens ("alpha<br>beta|gamma"); after
    markup splitting the span aligns with plain PDF words."""
    doc: dict[str, Any] = {
        "page_content": "|_alpha<br>beta|gamma delta epsilon zeta",
        "metadata": {
            "doc_id": "d-markup-glue",
            "page": 1,
            "page_coords": {
                1: [
                    _word(float(i * 22), 100.0, w)
                    for i, w in enumerate(
                        ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"]
                    )
                ]
            },
            "grounded_span": "|_alpha<br>beta|gamma delta epsilon zeta",
        },
    }

    annotations = extract_annotations_from_docs([doc])

    assert annotations
    assert max(a["x"] + a["width"] for a in annotations) >= 130.0


def test_long_span_with_interleaved_token_paints_via_bigram_coverage() -> None:
    """A long span whose positional window is broken by one interleaved
    PDF token (table reading order) still paints when unique-bigram
    coverage is high; short spans keep the strict rule (pinned above)."""
    toks = [f"t{i}" for i in range(12)]
    coords_words = toks[:4] + ["junk"] + toks[4:]
    doc: dict[str, Any] = {
        "page_content": " ".join(toks),
        "metadata": {
            "doc_id": "d-interleave",
            "page": 1,
            "page_coords": {
                1: [_word(float(i * 22), 100.0, w) for i, w in enumerate(coords_words)]
            },
            "grounded_span": " ".join(toks),
        },
    }

    annotations = extract_annotations_from_docs([doc])

    assert annotations
    assert all(a["page"] == 1 for a in annotations)


def test_persisted_multipage_doc_fresh_extracts_on_cache_miss(
    tmp_path: Any, monkeypatch: Any
) -> None:
    """캐시 미스 시 PDF에서 신선 추출하고 캐시에 되돌려 저장한다."""
    import pymupdf as fitz

    coord_cache = _isolated_coord_cache(tmp_path, monkeypatch)
    try:
        pdf_file = tmp_path / "two-page.pdf"
        pdf = fitz.open()
        for _ in range(2):
            page = pdf.new_page()
            page.insert_text((72, 72), "alpha beta gamma")
        pdf.save(str(pdf_file))
        pdf.close()
        file_hash = "hash-lean-fresh"
        doc: dict[str, Any] = {
            "page_content": "alpha beta gamma",
            "metadata": {
                "doc_id": "d-lean-fresh",
                "page": 1,
                "pages": [1, 2],
                "file_hash": file_hash,
                "file_path": str(pdf_file),
            },
        }

        annotations = extract_annotations_from_docs([doc])

        assert {a["page"] for a in annotations} == {1, 2}
        assert coord_cache.get_coords_sync(file_hash, 2) is not None
    finally:
        _close_coord_cache(coord_cache)
