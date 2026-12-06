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
