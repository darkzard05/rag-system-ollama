from langchain_core.documents import Document

from core.graph._retrieval import _merge_adjacent_chunks


def test_merge_adjacent_chunks_preserves_rerank_order():
    """F3: _merge_adjacent_chunks가 리랭커의 관련도 순서(rerank order)를 파괴하지 않고 유지하는지 검증."""
    # 리랭커가 결정한 순서: Doc 2 (page 1, chunk 2)가 Doc 1 (page 1, chunk 1)보다 더 관련성이 높다고 판단함 (rerank_score 순)
    doc_chunk2 = Document(
        page_content="Content of chunk 2",
        metadata={
            "source": "doc.pdf",
            "page": 1,
            "chunk_index": 2,
            "rerank_score": 0.9,
        },
    )
    doc_chunk1 = Document(
        page_content="Content of chunk 1",
        metadata={
            "source": "doc.pdf",
            "page": 1,
            "chunk_index": 1,
            "rerank_score": 0.8,
        },
    )
    # 다른 페이지의 독립된 문서
    doc_other = Document(
        page_content="Content of other page",
        metadata={
            "source": "doc.pdf",
            "page": 2,
            "chunk_index": 1,
            "rerank_score": 0.7,
        },
    )

    # 입력 순서 = 리랭크 순서 (chunk2가 chunk1보다 앞에 옴)
    input_docs = [doc_chunk2, doc_chunk1, doc_other]

    merged = _merge_adjacent_chunks(input_docs)

    # 기대 결과:
    # 1. chunk2와 chunk1은 같은 페이지(1)이고 인접하므로 병합되어야 함.
    # 2. 병합 그룹의 위치는 리랭크 순서상 먼저 나타난 chunk2의 자리(첫 번째)를 유지한다.
    #    (전역 정렬 시절의 그룹 재배치 금지 — 70e7180의 의도)
    # 3. 그룹 내부 본문은 문서 순서(chunk1 → chunk2)로 읽혀야 한다. 리랭크 순서는
    #    그룹 간 순서에만 적용되고, 병합된 연속 문맥을 역순으로 읽히면 문장이 깨진다.
    assert len(merged) == 2
    content = merged[0].page_content
    idx2 = content.find("Content of chunk 2")
    idx1 = content.find("Content of chunk 1")
    assert idx1 < idx2, "병합 본문이 문서 순서가 아닙니다."
    assert merged[1].metadata["page"] == 2
