"""Malformed rerank_score metadata must not crash retrieval/generation.

Behavior under test: a None or non-numeric rerank_score is treated as
0.0 by the shared score conversion, so _filter_min_section_len still
keeps its best-document fallback and _apply_ctx_guard still trims.
The single-conversion-owner source gate lives in test_safe_score_gate.py.
"""

from langchain_core.documents import Document

from core.graph._generate import _apply_ctx_guard
from core.graph._retrieval import _filter_min_section_len


def test_filter_min_section_len_tolerates_none_score() -> None:
    docs = [
        Document(page_content="# only header", metadata={"rerank_score": None}),
        Document(page_content=".", metadata={"rerank_score": 0.1}),
    ]

    kept = _filter_min_section_len(docs)

    assert kept == [docs[1]]


def test_filter_min_section_len_tolerates_non_numeric_score() -> None:
    docs = [Document(page_content="# only header", metadata={"rerank_score": "n/a"})]

    kept = _filter_min_section_len(docs)

    assert kept == docs


def test_ctx_guard_tolerates_none_score_over_budget() -> None:
    big = "word " * 4000
    docs = [
        Document(page_content=big, metadata={"rerank_score": None, "page": 1}),
        Document(page_content=big, metadata={"rerank_score": 0.5, "page": 2}),
        Document(page_content=big, metadata={"rerank_score": 0.4, "page": 3}),
    ]

    kept, _context, _removed = _apply_ctx_guard(docs, "query about something")

    assert 1 <= len(kept) <= len(docs)
