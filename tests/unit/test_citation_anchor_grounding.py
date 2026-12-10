"""Citation anchors must resolve to the source sentence they cite.

``_enrich_citations`` fills ``text_span`` from the model-supplied anchor. A 4B
model can paraphrase or invent that anchor, and the ungrounded string then
becomes the highlight target — the UI points at words the document never
said. The prompt caps the anchor at a few keywords, so returning the bare
anchor also narrows the excerpt and the PDF highlight to those words (and a
repeated one/two-token span is dropped by highlight grounding entirely).
These tests pin the observable span for the exact, formatting-variant,
paraphrased, abbreviation-adjacent, and unsupported-anchor cases, plus the
multi-page locus page resolution.
"""

from __future__ import annotations

from typing import Any

from langchain_core.documents import Document

from core.graph._generate import _enrich_citations

_DOC = Document(
    page_content="CM3 uses causal masking for image tokens. It has 13B parameters.",
    metadata={"doc_id": "abc123", "page": 3, "rerank_score": 0.9},
)


def _coords(words: list[str]) -> list[tuple[int, int, int, int, str]]:
    return [(0, 0, 10, 10, w) for w in words]


def test_exact_anchor_expands_to_containing_sentence() -> None:
    out = _enrich_citations([{"doc_id": "abc123", "anchor": "causal masking"}], [_DOC])
    assert out[0]["text_span"] == "CM3 uses causal masking for image tokens."


def test_case_and_whitespace_variant_resolves_to_source_sentence() -> None:
    out = _enrich_citations(
        [{"doc_id": "abc123", "anchor": "CAUSAL   masking"}], [_DOC]
    )
    assert out[0]["text_span"] == "CM3 uses causal masking for image tokens."


def test_paraphrased_anchor_maps_to_best_overlap_sentence() -> None:
    out = _enrich_citations(
        [{"doc_id": "abc123", "anchor": "uses causal masking for tokens"}], [_DOC]
    )
    assert out[0]["text_span"] == "CM3 uses causal masking for image tokens."


def test_expansion_skips_abbreviation_periods() -> None:
    doc = Document(
        page_content=(
            "Aghajanyan et al. (2021) used structured documents. "
            "CM3 extends this work with images."
        ),
        metadata={"doc_id": "abbr", "page": 1},
    )
    out = _enrich_citations([{"doc_id": "abbr", "anchor": "CM3 extends"}], [doc])
    assert out[0]["text_span"] == "CM3 extends this work with images."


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


def test_multi_page_chunk_page_is_span_locus_not_chunk_start() -> None:
    meta: dict[str, Any] = {
        "doc_id": "mp",
        "page": 9,
        "pages": [9, 10],
        "page_coords": {
            9: _coords(["Figure", "6", "shows", "qualitative", "samples", "here"]),
            10: _coords(
                [
                    "CM3",
                    "is",
                    "fully",
                    "capable",
                    "of",
                    "acting",
                    "as",
                    "a",
                    "stand-alone",
                    "language",
                    "model",
                ]
            ),
        },
    }
    doc = Document(
        page_content=(
            "Figure 6 shows qualitative samples here. "
            "CM3 is fully capable of acting as a stand-alone language model."
        ),
        metadata=meta,
    )
    out = _enrich_citations(
        [{"doc_id": "mp", "anchor": "stand-alone language model"}], [doc]
    )
    assert out[0]["page"] == 10
    assert out[0]["text_span"] == (
        "CM3 is fully capable of acting as a stand-alone language model."
    )


def test_locus_tolerates_hyphen_split_tokenization() -> None:
    """Chunk text splits ``Causally-Masked`` at the line-break hyphen while
    PDF words keep it whole; the locus page must still resolve."""
    meta: dict[str, Any] = {
        "doc_id": "hyph",
        "page": 2,
        "pages": [2, 3],
        "page_coords": {
            2: _coords(["Traditional", "approaches", "to", "pre-training", "have"]),
            3: _coords(
                [
                    "Causally-Masked",
                    "Multimodal",
                    "Modeling",
                    "extends",
                    "this",
                    "work",
                    "by",
                    "modeling",
                    "full",
                    "document",
                    "structure",
                ]
            ),
        },
    }
    doc = Document(
        page_content=(
            "Traditional approaches to pre-training have focused on mixing. "
            "Causally- Masked Multimodal Modeling (CM3) extends this work by "
            "modeling full document structure."
        ),
        metadata=meta,
    )
    out = _enrich_citations([{"doc_id": "hyph", "anchor": "CM3 extends"}], [doc])
    assert out[0]["page"] == 3


def test_expansion_stops_before_figure_artifact_text() -> None:
    """Diagram labels spliced into the chunk sentence (no terminator)
    must not poison the span; expansion stops at the artifact onset."""
    doc = Document(
        page_content=(
            "However, at the core, the causally masked objective can do causal "
            "language **Causally** **Masked** **Language** **Model** |Monte "
            "Melkonian was a left-wing nationalist militant."
        ),
        metadata={"doc_id": "fig", "page": 2},
    )
    out = _enrich_citations(
        [{"doc_id": "fig", "anchor": "causally masked objective"}], [doc]
    )
    assert out[0]["text_span"] == (
        "However, at the core, the causally masked objective can do causal language"
    )


def test_table_anchored_expansion_keeps_markup_span() -> None:
    """An anchor inside table markup keeps the full span (the matcher
    splits markup glue); truncation only applies to prose prefixes."""
    doc = Document(
        page_content=(
            "|_Direct Supervision_<br>CM3-Medium 93.5 in the table. "
            "Following prose sentence here."
        ),
        metadata={"doc_id": "tbl", "page": 10},
    )
    out = _enrich_citations([{"doc_id": "tbl", "anchor": "Direct Supervision"}], [doc])
    assert out[0]["text_span"].startswith("|_Direct Supervision_")
    assert "93.5" in out[0]["text_span"]


def test_single_page_chunk_keeps_metadata_page() -> None:
    out = _enrich_citations([{"doc_id": "abc123", "anchor": "causal masking"}], [_DOC])
    assert out[0]["page"] == 3


def test_unknown_doc_id_is_dropped_not_preserved_verbatim() -> None:
    """Enrichment must not carry a fabricated span/page for an unknown doc."""
    out = _enrich_citations(
        [{"doc_id": "zzz", "anchor": "x", "text_span": "FAKE", "page": 99}],
        [_DOC],
    )
    assert out == []
