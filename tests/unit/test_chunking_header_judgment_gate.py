"""청킹 헤더 판단 드리프트 클래스의 행동 게이트.

``Header-Aware Chunking``은 프로젝트의 핵심 UNIQUE STYLE이지만, 헤더 감지·
분할 판단을 다룬 8回の 수정이 행동 핀 없이 릴리스됐다. 이 파일은 각 수정이
핀하는 서브계약을 직접 구동해 고정한며, 각각의 실제 pre-fix 소스에서 실패
하도록 설계되었다:

- ``1cbf418`` standalone 대문자 제목은 structure (리플로우 접착/헤더 미감지)
- ``4759379`` optimizer 병합 인접 판정은 문장 인덱스 속성 (문자 오프셋 아님)
- ``9bb1b2d`` incomplete-header 마크는 단어 전체 일치만 (부분 문자열 오탐)
- ``7936a33`` 첫 헤더가 길이와 무관하게 TITLE 슬롯을 소비
- ``a735fb4`` 토큰 예산 검증으로 잘린 꼬리 단어는 requeue (드롭 금지)

``3048179``(첫 줄 헤더 매칭)는 ``test_reference_region_gate.py``의
multi-line close 케이스가 이미 핀하므로 여기 중복하지 않는다.
"""

from __future__ import annotations

import numpy as np
import pytest

from core.semantic_chunker import EmbeddingBasedSemanticChunker


class _MockEmbedder:
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.1] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [0.1]


def _chunker(**kwargs: object) -> EmbeddingBasedSemanticChunker:
    return EmbeddingBasedSemanticChunker(embedder=_MockEmbedder(), **kwargs)  # type: ignore[arg-type]


def _sentence(text: str, idx: int, is_header: bool = False) -> dict:
    return {
        "text": text,
        "start": idx * 100,
        "end": idx * 100 + len(text),
        "is_header": is_header,
    }


def _embeddings(n: int) -> np.ndarray:
    return np.tile(np.array([1.0, 0.0]), (n, 1))


# --- 1cbf418: 대문자 제목 = structure -----------------------------------------


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("METHODS", "structure"),
        ("RELATED WORK", "structure"),
        ("3 RESULTS", "structure"),
        ("# Header", "structure"),
        ("AB", "text"),  # 3문자 미만 대문자는 제목으로 보지 않는다
        ("Methods and Materials", "text"),  # 혼합 케이스는 본문
        ("normal sentence.", "text"),
        ("- item", "list_marker"),
    ],
)
def test_line_kind_classifies_standalone_uppercase_titles(
    line: str, expected: str
) -> None:
    """pre-fix(1cbf418^): 대문자 제목이 text로 분류된다."""
    assert EmbeddingBasedSemanticChunker._line_kind(line) == expected


def test_reflow_keeps_uppercase_title_unglued() -> None:
    """대문자 제목 뒤 본문 문장이 공백으로 접착되면 안 된다 (pre-fix: 접착됨)."""
    out = _chunker()._reflow_wrapped_lines(
        "METHODS\nThe protocol was run twice for verification."
    )
    assert out == "METHODS\nThe protocol was run twice for verification."
    # 대조: 일반 텍스트 줄바꿈은 여전히 리플로우 병합된다 (과도 차단 방지).
    assert _chunker()._reflow_wrapped_lines("first line\nsecond line") == (
        "first line second line"
    )


def test_find_breakpoints_forces_break_at_flagged_uppercase_header() -> None:
    """is_header 플래그가 선 헤더도 강제 분할 지점 (HEADER_SIMPLE 외 경로).

    pre-fix(1cbf418^): #-매칭만 강제 분할에 반영돼 대문자 제목 분기가 사라진다.
    """
    chunker = _chunker()
    sentences = [
        _sentence("intro sentence before the title", 0),
        _sentence("METHODS", 1, is_header=True),
    ]
    # 유사도 분기점이 nothing을 내는 거리열(0.0)로도 헤더 분할이 살아 있어야 한다.
    bps = chunker._find_breakpoints([0.0, 0.0], sentences)
    assert 1 in bps, f"flagged header must force a breakpoint, got {bps}"
    # 대조: 마크다운 헤더 분기(기존 경로)도 유지된다.
    md_sentences = [
        _sentence("intro sentence before the title", 0),
        _sentence("# Methods", 1, is_header=True),
    ]
    assert 1 in chunker._find_breakpoints([0.0, 0.0], md_sentences)


# --- 4759379: optimizer 병합 인접 판정 ----------------------------------------


def _opt_chunk(
    text: str,
    start: int,
    end: int,
    sent_start: int,
    sent_end: int,
) -> dict:
    return {
        "text": text,
        "start": start,
        "end": end,
        "vector": np.array([1.0, 0.0]),
        "current_section": "S",
        "is_hard_split": False,
        "_sentence_start": sent_start,
        "_sentence_end": sent_end,
    }


def test_optimizer_merges_adjacent_by_sentence_index() -> None:
    """문장 인덱스로 인접하면 문자 오프셋이 어긋나도 병합된다.

    pre-fix(4759379^): 문자 오프셋 동등 비교는 실제 청크에서 절대 성립하지
    않아 병합이 죽은 코드였다 → 청크 2개가 남는다.
    """
    chunks = [
        _opt_chunk("alpha beta", 0, 10, 0, 5),
        # separators: prev.end(10) + 1 == start(11) — 실제 문장 오프셋 모양.
        _opt_chunk("gamma delta", 11, 22, 5, 9),
    ]
    optimized = _chunker()._optimize_chunk_sizes(chunks)
    assert len(optimized) == 1
    assert optimized[0]["text"] == "alpha beta gamma delta"


def test_optimizer_never_merges_overlapping_sentence_ranges() -> None:
    """문장 구간이 겹치면 문자 오프셋이 인접해 보여도 병합하지 않는다.

    pre-fix(4759379^): end==start로 보고 병합 → 공유 문장이 중복된다.
    """
    chunks = [
        _opt_chunk("alpha", 0, 10, 0, 10),
        _opt_chunk("beta", 10, 20, 8, 18),  # 8 < 10: overlap pullback
    ]
    optimized = _chunker()._optimize_chunk_sizes(chunks)
    assert len(optimized) == 2
    assert [c["text"] for c in optimized] == ["alpha", "beta"]


# --- 9bb1b2d: incomplete-header 마크 단어 전체 일치 ----------------------------


def test_complete_title_ending_with_marker_letter_is_not_pending() -> None:
    """'DATA'는 'A'로 끝나도 complete 제목 — 섹션으로 설정되어야 한다.

    pre-fix(9bb1b2d^): bare endswith가 부분 문자열에서 발화해 pending으로
    분류되고 섹션이 'Front Matter'에 남는다.
    """
    sentences = [_sentence("# DATA", 0, is_header=True), _sentence("body one", 1)]
    chunks = _chunker()._group_sentences_into_chunks(sentences, {0}, _embeddings(2), [])
    assert chunks[0]["current_section"] == "DATA"


def test_true_incomplete_header_still_merges_with_next_header() -> None:
    """실제 incomplete 제목('... OF')은 다음 헤더와 병합된다 (과도 수정 방지)."""
    sentences = [
        _sentence("# STUDY OF", 0, is_header=True),
        _sentence("# COHORT DESIGN", 1, is_header=True),
        _sentence("body two", 2),
    ]
    chunks = _chunker()._group_sentences_into_chunks(
        sentences, {0, 1}, _embeddings(3), [1]
    )
    # 그룹 [0,1)은 헤더-only 그룹(기존 동작), [1,3)이 병합 제목을 싣는다.
    merged_sections = [c["current_section"] for c in chunks]
    assert "STUDY OF COHORT DESIGN" in " ".join(merged_sections)
    assert any(s.startswith("TITLE:") for s in merged_sections)


# --- 7936a33: 첫 헤더의 TITLE 슬롯 소비 ---------------------------------------


def test_first_header_consumes_title_slot_regardless_of_length() -> None:
    """짧은 첫 헤더('ABSTRACT')도 TITLE 슬롯을 소비 — 다음 헤더가 TITLE 금지.

    pre-fix(7936a33^): 짧은 첫 헤더에서 플래그가 남아 다음 긴 헤더가
    'TITLE: BIBLIOGRAPHY'로 오분류된다.
    """
    sentences = [
        _sentence("# ABSTRACT", 0, is_header=True),
        _sentence("body one", 1),
        _sentence("# BIBLIOGRAPHY", 2, is_header=True),
        _sentence("body two", 3),
    ]
    chunks = _chunker()._group_sentences_into_chunks(
        sentences, {0, 2}, _embeddings(4), [2]
    )
    assert chunks[0]["current_section"] == "ABSTRACT"
    assert chunks[1]["current_section"] == "BIBLIOGRAPHY"


def test_long_first_header_still_gets_title_prefix() -> None:
    """긴 첫 헤더는 계속 'TITLE: ...' 슬롯을 받는다 (과도 수정 방지)."""
    sentences = [
        _sentence("# METHODOLOGY AND MATERIALS", 0, is_header=True),
        _sentence("body one", 1),
    ]
    chunks = _chunker()._group_sentences_into_chunks(sentences, {0}, _embeddings(2), [])
    assert chunks[0]["current_section"] == "TITLE: METHODOLOGY AND MATERIALS"


# --- a735fb4: 토큰 예산 검증 잘림 단어 requeue --------------------------------


def test_token_budget_split_never_drops_tail_words() -> None:
    """검증이 구간을 줄이면 잘린 꼬리 단어도 requeue되어 유실되지 않는다.

    pre-fix(a735fb4^): shrink된 구간의 꼬리 단어('yyyyy')가 통째로 사라진다.
    """
    # 문자 수 = 토큰 수: 단어별 합(5+5=10)은 예산 이하지만 결합 텍스트
    # (공백 포함 11자)는 예산 초과 → 검증 shrink가 반드시 발화한다.
    chunker = _chunker(token_count_fn=lambda texts: [len(t) for t in texts])
    sentence = _sentence("xxxxx yyyyy zzzzz", 0)

    pieces = chunker._split_one_sentence_by_tokens(sentence, budget=10)

    words_in_pieces = sorted(w for p in pieces for w in p["text"].split())
    assert words_in_pieces == ["xxxxx", "yyyyy", "zzzzz"]
    assert all(len(p["text"]) <= 10 for p in pieces)
    assert all(p.get("is_hard_split") for p in pieces)
