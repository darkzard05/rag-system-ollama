"""Highlight alignment must paint only loci that actually contain the span.

Pins the defects proven against ``extract_annotations_from_docs``:
a beyond-window exact match shadowed by an early window tie, a half-matching
locus accepted as a span, a loose fallback painting isolated page-wide words,
ambiguous one/two-token spans binding to the first occurrence, negative or
overflowed geometry served as boxes, malformed document text crashing the
extraction, a lone stopword painting every PDF line through the fitz path,
and annotation-memo payloads served without page/geometry validation.
"""

from __future__ import annotations

import contextlib
import importlib
import sqlite3
import time
from pathlib import Path
from typing import Any

from common.utils import extract_annotations_from_docs


def _word(x: float, y: float, text: str) -> tuple[float, float, float, float, str]:
    return (x, y, x + 20.0, y + 10.0, text)


def _doc(
    content: Any,
    coords: list[Any],
    *,
    grounded: str | None = None,
) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "doc_id": "d-hardening",
        "page": 1,
        "word_coords": coords,
    }
    if grounded is not None:
        meta["grounded_span"] = grounded
    return {"page_content": content, "metadata": meta}


def test_exact_match_beyond_window_beats_early_window_tie() -> None:
    toks = [f"t{i}" for i in range(30)]
    early = toks[:20] + [f"junk{i}" for i in range(10)]
    coords = [_word(i * 22, 100.0, w) for i, w in enumerate(early)]
    coords += [_word(i * 22, 900.0, w) for i, w in enumerate(toks)]
    doc = _doc(" ".join(toks), coords)

    annotations = extract_annotations_from_docs([doc])

    assert annotations
    assert all(a["y"] >= 900.0 for a in annotations)


def test_half_matching_locus_paints_nothing() -> None:
    toks = [f"w{i}" for i in range(20)]
    locus = [t if i % 2 == 0 else f"junk{i}" for i, t in enumerate(toks)]
    coords = [_word(i * 22, 100.0, w) for i, w in enumerate(locus)]
    doc = _doc(" ".join(toks), coords)

    assert extract_annotations_from_docs([doc]) == []


def test_loose_fallback_paints_only_contiguous_runs() -> None:
    content = (
        "alpha beta gamma delta epsilon zeta eta theta iota kappa "
        "lambda mu nu xi omicron pi rho sigma quantum leap"
    )
    coords = [_word(i * 22, 0.0, f"filler{i}") for i in range(25)]
    seq = ["alpha", "fill1", "gamma", "fill2", "iota", "fill3", "sigma", "fill4"]
    coords += [_word(i * 22, 50.0, w) for i, w in enumerate(seq)]
    coords += [_word(i * 22, 300.0, f"tail{i}") for i in range(10)]
    coords += [_word(0.0, 900.0, "quantum"), _word(22.0, 900.0, "leap")]
    doc = _doc(content, coords)

    annotations = extract_annotations_from_docs([doc])

    assert all(a["y"] != 50.0 for a in annotations)
    assert any(a["y"] == 900.0 for a in annotations)


def test_single_token_span_with_multiple_occurrences_paints_nothing() -> None:
    coords = [_word(0.0, 0.0, "the")]
    coords += [
        _word(i * 22, 100.0, w)
        for i, w in enumerate(
            ["specific", "body", "sentence", "explains", "the", "result", "clearly"]
        )
    ]
    doc = _doc("the", coords, grounded="the")

    assert extract_annotations_from_docs([doc]) == []


def test_single_token_span_with_unique_occurrence_paints() -> None:
    coords = [
        _word(i * 22, 100.0, w) for i, w in enumerate(["the", "quantum", "result"])
    ]
    doc = _doc("quantum", coords, grounded="quantum")

    annotations = extract_annotations_from_docs([doc])

    assert annotations
    assert all(a["y"] == 100.0 for a in annotations)


def test_two_token_span_with_multiple_occurrences_paints_nothing() -> None:
    coords = [_word(0.0, 0.0, "annual"), _word(22.0, 0.0, "report")]
    coords += [
        _word(i * 22, 200.0, w)
        for i, w in enumerate(
            ["the", "annual", "report", "shows", "revenue", "growth", "this", "year"]
        )
    ]
    doc = _doc("annual report", coords, grounded="annual report")

    assert extract_annotations_from_docs([doc]) == []


def test_two_token_span_with_unique_occurrence_paints() -> None:
    coords = [
        _word(i * 22, 100.0, w)
        for i, w in enumerate(["cm3", "uses", "causal", "masking", "here"])
    ]
    doc = _doc("causal masking", coords, grounded="causal masking")

    annotations = extract_annotations_from_docs([doc])

    assert annotations
    assert all(a["y"] == 100.0 for a in annotations)


def test_negative_coords_paint_nothing() -> None:
    coords = [_word(-100.0, 100.0, "alpha"), _word(-70.0, 100.0, "beta")]
    doc = _doc("alpha beta", coords)

    assert extract_annotations_from_docs([doc]) == []


def test_overflowed_line_geometry_paints_nothing() -> None:
    coords = [
        (-1e308, 100.0, -1e308 + 20.0, 110.0, "alpha"),
        (1e308 - 20.0, 100.0, 1e308, 110.0, "beta"),
    ]
    doc = _doc("alpha beta", coords)

    assert extract_annotations_from_docs([doc]) == []


def test_malformed_page_content_paints_nothing_without_crashing() -> None:
    coords = [_word(0.0, 100.0, "alpha"), _word(22.0, 100.0, "beta")]

    assert extract_annotations_from_docs([_doc(None, coords)]) == []
    assert extract_annotations_from_docs([_doc(12345, coords)]) == []


def test_fitz_grounded_lone_stopword_paints_nothing(tmp_path: Path) -> None:
    import pymupdf as fitz

    pdf_path = tmp_path / "stopword.pdf"
    pdf = fitz.open()
    page = pdf.new_page()
    page.insert_text((72, 72), "annual report header")
    page.insert_text((72, 108), "the central result appears here")
    page.insert_text((72, 144), "footer mentions the topic again")
    pdf.save(str(pdf_path))
    pdf.close()
    doc: dict[str, Any] = {
        "page_content": "the central result appears here",
        "metadata": {
            "doc_id": "d-stopword",
            "page": 1,
            "file_path": str(pdf_path),
            "grounded_span": "the",
        },
    }

    assert extract_annotations_from_docs([doc]) == []


def test_fitz_grounded_unique_short_phrase_paints_its_line(tmp_path: Path) -> None:
    import pymupdf as fitz

    pdf_path = tmp_path / "short_phrase.pdf"
    pdf = fitz.open()
    page = pdf.new_page()
    page.insert_text((72, 72), "unrelated opening words fill this line")
    page.insert_text((72, 108), "cm3 uses causal masking for tokens")
    pdf.save(str(pdf_path))
    pdf.close()
    doc: dict[str, Any] = {
        "page_content": "cm3 uses causal masking for tokens",
        "metadata": {
            "doc_id": "d-short-phrase",
            "page": 1,
            "file_path": str(pdf_path),
            "grounded_span": "causal masking",
        },
    }

    annotations = extract_annotations_from_docs([doc])

    assert annotations
    assert all(a["y"] > 90 for a in annotations)


def _isolated_coord_cache(tmp_path: Path, monkeypatch: Any) -> Any:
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


def test_memo_wrong_page_and_negative_payload_is_not_served(
    tmp_path: Path, monkeypatch: Any
) -> None:
    import asyncio

    from cache.coord_cache import memo_norm_hash

    coord_cache = _isolated_coord_cache(tmp_path, monkeypatch)
    try:
        content = "alpha beta gamma"
        key_hash = memo_norm_hash(content)
        dummy_pdf = tmp_path / "dummy.pdf"
        dummy_pdf.write_bytes(b"%PDF-1.4")
        bad = [
            {
                "page": 2,
                "x": -50.0,
                "y": -20.0,
                "width": 30.0,
                "height": 10.0,
                "color": "red",
            }
        ]
        coord_cache.save_annotation_memo_sync("hash-bad", 1, key_hash, bad)
        doc: dict[str, Any] = {
            "page_content": content,
            "metadata": {
                "doc_id": "d-memo-bad",
                "page": 1,
                "file_path": str(dummy_pdf),
                "file_hash": "hash-bad",
            },
        }

        assert extract_annotations_from_docs([doc]) == []
    finally:
        with contextlib.suppress(Exception):
            asyncio.run(coord_cache.close())


def test_memo_nonfinite_legacy_row_is_not_served(
    tmp_path: Path, monkeypatch: Any
) -> None:
    import asyncio

    import orjson

    from cache.coord_cache import memo_norm_hash

    coord_cache = _isolated_coord_cache(tmp_path, monkeypatch)
    try:
        content = "alpha beta gamma"
        key_hash = memo_norm_hash(content)
        dummy_pdf = tmp_path / "dummy.pdf"
        dummy_pdf.write_bytes(b"%PDF-1.4")
        good = [
            {
                "page": 1,
                "x": 10.0,
                "y": 20.0,
                "width": 30.0,
                "height": 10.0,
                "color": "red",
            }
        ]
        assert coord_cache.save_annotation_memo_sync("hash-memo", 1, key_hash, good)
        doc: dict[str, Any] = {
            "page_content": content,
            "metadata": {
                "doc_id": "d-memo-good",
                "page": 1,
                "file_path": str(dummy_pdf),
                "file_hash": "hash-memo",
            },
        }
        assert extract_annotations_from_docs([doc]) == good

        bad_inf = [
            {
                "page": 1,
                "x": float("inf"),
                "y": float("nan"),
                "width": 30.0,
                "height": 10.0,
                "color": "red",
            }
        ]
        blob = orjson.dumps(bad_inf)
        db_path = tmp_path / "coord_cache" / "coords.db"
        with sqlite3.connect(db_path) as conn:
            conn.execute("DELETE FROM annotation_memo WHERE file_hash='hash-memo'")
            conn.execute(
                "INSERT INTO annotation_memo VALUES (?,?,?,?,?)",
                ("hash-memo", 1, key_hash, blob, time.time()),
            )
            conn.commit()

        assert extract_annotations_from_docs([doc]) == []
    finally:
        with contextlib.suppress(Exception):
            asyncio.run(coord_cache.close())
