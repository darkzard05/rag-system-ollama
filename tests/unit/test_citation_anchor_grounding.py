"""Citation anchors must resolve to text that exists in the source chunk.

``_enrich_citations`` fills ``text_span`` from the model-supplied anchor. A 4B
model can paraphrase or invent that anchor, and the ungrounded string then
becomes the highlight target — the UI points at words the document never said.
These tests pin the observable span for the exact, formatting-variant, and
unsupported-anchor cases.
"""

from __future__ import annotations

from langchain_core.documents import Document

from core.graph._generate import _enrich_citations

_DOC = Document(
    page_content="CM3 uses causal masking for image tokens. It has 13B parameters.",
    metadata={"doc_id": "abc123", "page": 3, "rerank_score": 0.9},
)


def test_exact_anchor_is_preserved_verbatim() -> None:
    out = _enrich_citations([{"doc_id": "abc123", "anchor": "causal masking"}], [_DOC])
    assert out[0]["text_span"] == "causal masking"


def test_case_and_whitespace_variant_resolves_to_source_span() -> None:
    out = _enrich_citations(
        [{"doc_id": "abc123", "anchor": "CAUSAL   masking"}], [_DOC]
    )
    assert out[0]["text_span"] == "causal masking"


def test_ungrounded_anchor_never_becomes_a_text_span() -> None:
    out = _enrich_citations(
        [{"doc_id": "abc123", "anchor": "hallucinated claim"}], [_DOC]
    )
    assert out[0]["text_span"] == _DOC.page_content[:100]


def test_whitespace_only_anchor_falls_back_to_source_text() -> None:
    spaced = Document(
        page_content="alpha   beta",
        metadata={"doc_id": "spaced", "page": 1},
    )
    out = _enrich_citations([{"doc_id": "spaced", "anchor": "   "}], [spaced])
    assert out[0]["text_span"] == "alpha   beta"


def test_unknown_doc_id_is_dropped_not_preserved_verbatim() -> None:
    """Enrichment must not carry a fabricated span/page for an unknown doc."""
    out = _enrich_citations(
        [{"doc_id": "zzz", "anchor": "x", "text_span": "FAKE", "page": 99}],
        [_DOC],
    )
    assert out == []
