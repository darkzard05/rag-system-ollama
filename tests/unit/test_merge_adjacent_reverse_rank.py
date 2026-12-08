"""Merging adjacent chunks must read in document order, not rank order.

Behavior under test: when rerank order puts the later chunk first,
the merged context still reads earlier text first, and the merged
metadata spans the full start/end range of both chunks.
"""

from langchain_core.documents import Document

from core.graph._retrieval import _merge_adjacent_chunks


def _doc(text: str, start: int, end: int, idx: int, score: float) -> Document:
    return Document(
        page_content=text,
        metadata={
            "source": "f.pdf",
            "page": 3,
            "current_section": "S",
            "start_index": start,
            "end_index": end,
            "chunk_index": idx,
            "rerank_score": score,
        },
    )


def test_reversed_rank_pair_merges_in_document_order() -> None:
    later = _doc("SECOND-HALF-TEXT " * 10, 100, 200, 5, 0.9)
    earlier = _doc("FIRST-HALF-TEXT " * 10, 0, 100, 4, 0.8)

    out = _merge_adjacent_chunks([later, earlier], max_tokens=800)

    assert len(out) == 1
    assert out[0].page_content.startswith("FIRST-HALF-TEXT")
    assert out[0].metadata["start_index"] == 0
    assert out[0].metadata["end_index"] == 200
    assert out[0].metadata["chunk_index"] == 4


def test_reversed_rank_triple_merges_in_document_order() -> None:
    third = _doc("THIRD", 200, 300, 6, 0.95)
    second = _doc("SECOND", 100, 200, 5, 0.9)
    first = _doc("FIRST", 0, 100, 4, 0.8)

    out = _merge_adjacent_chunks([third, second, first], max_tokens=800)

    assert len(out) == 1
    assert out[0].page_content == "FIRST\n\nSECOND\n\nTHIRD"
    assert out[0].metadata["start_index"] == 0
    assert out[0].metadata["end_index"] == 300
    assert out[0].metadata["chunk_index"] == 4
    assert out[0].metadata["rerank_score"] == 0.95


def test_forward_rank_pair_still_merges_in_document_order() -> None:
    earlier = _doc("FIRST", 0, 100, 4, 0.8)
    later = _doc("SECOND", 100, 200, 5, 0.9)

    out = _merge_adjacent_chunks([earlier, later], max_tokens=800)

    assert len(out) == 1
    assert out[0].page_content == "FIRST\n\nSECOND"
    assert out[0].metadata["start_index"] == 0
    assert out[0].metadata["end_index"] == 200
    assert out[0].metadata["chunk_index"] == 5
