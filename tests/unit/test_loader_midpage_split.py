"""로더 중간 페이지 헤더 분할 게이트 — 섹션 라벨 드리프트 클래스.

``load_pdf_docs``는 페이지 단위로 Document를 만들지만, 한 페이지 안에
이전 섹션 본문과 새 헤더가 함께 있으면 페이지 전체를 마지막 헤더 라벨로
덮어 본문이 검색에서 유실됐다. 두 수정이 행동 핀 없이 릴리스됐다:

- ``9e9e60c`` "split pages at mid-page headings so body text keeps its
  section": 헤더 앞 본문은 이전 섹션으로 분리.
- ``9eea614`` "label each mid-page segment with its own heading": 한
  페이지에 두 헤더가 있으면 사이 본문은 첫 헤더 소유.

각 테스트는 실제 pre-fix 소스(``9e9e60c^`` / ``9eea614^``)에서 실패한다.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document

from core.document_processor import load_pdf_docs


async def _load_one_page(text: str, toc_items: list[list[object]]) -> list[Document]:
    """to_markdown/mock 하네스로 1페이지 문서를 로드하고 Documents를 반환."""
    with (
        patch("pymupdf.open") as mock_fitz_open,
        patch("pymupdf4llm.to_markdown") as mock_to_md,
        patch("core.document_processor.compute_file_hash", return_value="hash123"),
        patch("core.document_processor.SessionManager"),
    ):
        mock_doc = MagicMock()
        mock_doc.__len__.return_value = 1
        mock_doc.get_toc.return_value = toc_items
        mock_fitz_open.return_value = mock_doc
        mock_to_md.return_value = [
            {
                "text": text,
                "metadata": {"page": 1, "page_count": 1},
                "words": [],
                "toc_items": toc_items,
            }
        ]
        return await load_pdf_docs("dummy.pdf", "dummy.pdf")


@pytest.mark.asyncio
async def test_midpage_heading_keeps_body_in_previous_section() -> None:
    """헤더 앞 본문은 이전 섹션 라벨을 유지한다.

    pre-fix(9e9e60c^): 페이지 전체가 마지막 헤더('Introduction')로 라벨링
    되어 이전 섹션 본문이 유실된다.
    """
    docs = await _load_one_page(
        "previous body text\nIntroduction\nnew body text",
        [[1, "Introduction", 1]],
    )
    assert len(docs) == 2, f"mid-page heading must split the page, got {len(docs)}"
    assert docs[0].page_content == "previous body text"
    assert docs[0].metadata["current_section"] == "Cover / Overview"
    assert "Introduction" in docs[1].page_content
    assert "new body text" in docs[1].page_content
    assert docs[1].metadata["current_section"] == "Introduction"


@pytest.mark.asyncio
async def test_two_headings_on_one_page_label_middle_segment_with_first() -> None:
    """한 페이지의 두 헤더 사이 본문은 첫 헤더 소유, 꼬리 구간은 둘째 헤더 소유.

    pre-fix(9eea614^): current_section(둘째 헤더) 기준 단일 분할만 있어
    'body1'(첫 헤더 소유)이 이전 섹션으로 오라벨된다.
    """
    docs = await _load_one_page(
        "body0\nA\nbody1\nB\nbody2",
        [[1, "A", 1], [1, "B", 2]],
    )
    segments = [(d.page_content, d.metadata["current_section"]) for d in docs]
    assert segments == [
        ("body0", "Cover / Overview"),
        ("A\nbody1", "A"),
        ("B\nbody2", "B"),
    ]


@pytest.mark.asyncio
async def test_heading_at_page_top_gets_its_own_section_without_empty_segment() -> None:
    """페이지 첫 줄이 헤더면 이전 섹션 빈 구간을 만들지 않는다 (과도 분할 방지)."""
    docs = await _load_one_page("A\nbody0", [[1, "A", 1]])
    assert len(docs) == 1
    assert docs[0].page_content == "A\nbody0"
    assert docs[0].metadata["current_section"] == "A"


@pytest.mark.asyncio
async def test_page_without_headings_keeps_single_document() -> None:
    """헤더가 없는 페이지는 기존 계약(페이지당 1 Document)을 유지한다."""
    docs = await _load_one_page("plain body text only", [[1, "Introduction", 1]])
    assert len(docs) == 1
    assert docs[0].metadata["current_section"] == "Introduction"
