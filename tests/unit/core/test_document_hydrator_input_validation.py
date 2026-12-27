"""Hydrator 입력 검증 계약 핀 — 범위 초과 페이지 거부 + 온디스크 해시 확인.

두 수정이 행동 핀 없이 릴리스된 실수 클래스(각 2회 이상 발생, 같은 coord-cache
오염 경로)의 게이트:

- ``6685479`` "reject out-of-range pages instead of wrapping to the last
  page": ``doc_obj[page_num - 1]``에서 page 0은 ``doc_obj[-1]``(마지막
  페이지)로 래핑되어 coord cache가 page 0 아래로 오염된다.
- ``469181a`` "verify the on-disk hash before extracting coordinates":
  파일 교체 후 추출하면 새 파일의 좌표가 옛(build) 해시 아래 저장된다.

이 파일의 각 테스트는 실제 pre-fix 소스(``6685479^`` / ``469181a^``)에서
실패하도록 설계되었다(게이트 자체의 non-vacuity 증명).
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, patch

import pymupdf
import pytest
from langchain_core.documents import Document

from core import document_hydrator
from core.document_hydrator import _extract_pages_words_sync, hydrate_documents
from core.document_processor import compute_file_hash

_FAKE_WORDS = [("w", 1.0, 2.0, 3.0, 4.0, "w")]


def _make_two_page_pdf(path: Path) -> None:
    """페이지별 고유 텍스트가 있는 실제 2페이지 PDF를 생성한다."""
    doc = pymupdf.open()
    for i in range(2):
        page = doc.new_page()
        page.insert_text((72, 72), f"PAGE-{i + 1} UNIQUE TOKEN")
    doc.save(str(path))
    doc.close()


def _make_doc(path: str, file_hash: str, pages: list[int]) -> Document:
    return Document(
        page_content="content",
        metadata={
            "file_path": path,
            "file_hash": file_hash,
            "page": pages[0],
            "pages": pages,
            "has_coordinates": True,
        },
    )


# --- 범위 초과 페이지 거부 (6685479) ------------------------------------------


def test_out_of_range_pages_are_rejected_not_wrapped(tmp_path: Path) -> None:
    """page 0(및 상한 초과)은 마지막 페이지로 래핑되지 않고 거부되어야 한다.

    pre-fix(6685479^): page 0은 ``doc_obj[-1]``로 래핑되어 마지막 페이지의
    좌표를 돌려준다 → ``results[0] is None`` 단정이 실패한다.
    """
    pdf = tmp_path / "two_pages.pdf"
    _make_two_page_pdf(pdf)

    results = _extract_pages_words_sync(str(pdf), [(0, None), (1, None), (5, None)])

    assert results[0] is None, "page 0 must be rejected, not wrapped to the last page"
    assert results[1] is not None, "valid page 1 must still extract"
    assert results[2] is None, "page 5 beyond page_count must be rejected"


@pytest.mark.asyncio
async def test_page_zero_never_reaches_coord_cache(tmp_path: Path) -> None:
    """오염 경계 종단 검증: page 0 요청 문서는 어떤 페이지로도 저장되지 않는다.

    pre-fix(6685479^): page 0이 마지막 페이지 좌표로 추출되어
    ``save_coords(file_hash, 0, ...)``가 호출된다 → 단정 실패.
    """
    pdf = tmp_path / "two_pages.pdf"
    _make_two_page_pdf(pdf)
    doc = _make_doc(str(pdf), "h-range", [0])
    save_coords = AsyncMock(return_value=True)

    with (
        patch.object(
            document_hydrator.coord_cache,
            "get_coords_batch",
            return_value={},
        ),
        patch.object(document_hydrator.coord_cache, "save_coords", save_coords),
    ):
        await hydrate_documents([doc])

    save_coords.assert_not_awaited()
    assert doc.metadata.get("page_coords") == {}
    assert doc.metadata.get("coord_extract_failed") is True


# --- 온디스크 해시 확인 (469181a) ---------------------------------------------


@pytest.mark.asyncio
async def test_replaced_file_skips_extraction_under_old_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """빌드 해시와 다른 파일은 추출·저장 없이 coord_cache_error로 표시된다.

    pre-fix(469181a^): 해시 확인이 없어 새 바이트로 추출하고 옛 해시 아래
    저장한다 → extractor 호출/저장 단정이 실패한다.
    """
    pdf = tmp_path / "doc.pdf"
    _make_two_page_pdf(pdf)
    build_hash = compute_file_hash(str(pdf))
    assert len(build_hash) == 64  # sha256 hex gate in hydrate_documents

    doc = _make_doc(str(pdf), build_hash, [1])
    save_coords = AsyncMock(return_value=True)

    # 파일 교체: 빌드 이후 다른 내용으로 대체된 상황.
    pdf.write_bytes(b"%PDF-1.7 replaced after build")

    with (
        patch.object(
            document_hydrator.coord_cache,
            "get_coords_batch",
            return_value={},
        ),
        patch.object(
            document_hydrator,
            "_extract_pages_words_sync",
            return_value=[_FAKE_WORDS],
        ) as mock_extract,
        patch.object(document_hydrator.coord_cache, "save_coords", save_coords),
    ):
        await hydrate_documents([doc])

    mock_extract.assert_not_called()
    save_coords.assert_not_awaited()
    assert doc.metadata.get("coord_cache_error") is True
    assert "word_coords" not in doc.metadata


@pytest.mark.asyncio
async def test_hash_verification_failure_marks_error_and_skips(
    tmp_path: Path,
) -> None:
    """해시 확인 자체가 실패(OSError)하면 추출하지 않고 에러 마커를 남긴다.

    pre-fix(469181a^): 확인 경로가 없어 마커가 생기지 않는다.
    """
    pdf = tmp_path / "doc.pdf"
    _make_two_page_pdf(pdf)
    build_hash = compute_file_hash(str(pdf))
    doc = _make_doc(str(pdf), build_hash, [1])

    with (
        patch.object(
            document_hydrator.coord_cache,
            "get_coords_batch",
            return_value={},
        ),
        patch.object(
            document_hydrator,
            "_extract_pages_words_sync",
            return_value=[_FAKE_WORDS],
        ) as mock_extract,
        patch.object(document_hydrator.coord_cache, "save_coords", AsyncMock()),
        patch(
            "core.document_processor.compute_file_hash",
            side_effect=OSError("disk gone"),
        ),
    ):
        await hydrate_documents([doc])

    mock_extract.assert_not_called()
    assert doc.metadata.get("coord_cache_error") is True


@pytest.mark.asyncio
async def test_matching_hash_still_extracts_and_saves(
    tmp_path: Path,
) -> None:
    """해시 확인 통과(파일 동일) 시에는 추출·저장이 정상 동작한다 (과거료 방지)."""
    pdf = tmp_path / "doc.pdf"
    _make_two_page_pdf(pdf)
    build_hash = compute_file_hash(str(pdf))
    doc = _make_doc(str(pdf), build_hash, [1])
    save_coords = AsyncMock(return_value=True)

    with (
        patch.object(
            document_hydrator.coord_cache,
            "get_coords_batch",
            return_value={},
        ),
        patch.object(
            document_hydrator,
            "_extract_pages_words_sync",
            return_value=[_FAKE_WORDS],
        ) as mock_extract,
        patch.object(document_hydrator.coord_cache, "save_coords", save_coords),
    ):
        await hydrate_documents([doc])

    mock_extract.assert_called_once()
    save_coords.assert_awaited_once_with(build_hash, 1, _FAKE_WORDS)
    assert doc.metadata.get("coord_cache_error") is not True
    assert doc.metadata["page_coords"][1] == _FAKE_WORDS
