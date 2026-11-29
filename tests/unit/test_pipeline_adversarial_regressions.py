"""Regressions for weaknesses found by adversarial pipeline review."""

from langchain_core.documents import Document

from core.graph._generate import format_context


def test_format_context_coerces_non_numeric_score() -> None:
    doc = Document(
        page_content="body",
        metadata={"doc_id": "d1", "score": "0.91"},
    )

    context = format_context([doc])

    assert "[score:0.910]" in context
