"""Query signal helpers shared by preprocess and generate.

``preprocess`` uses these signals to pick ensemble weights, while ``generate``
uses the keyword signal to skip the short-answer regeneration pass for bare
term lookups (e.g. ``cm3``). Keeping the classification in one module prevents
the two call sites from drifting apart. Greeting-only routing also lives here
so ``preprocess`` cannot grow another inline copy of that decision.
"""

from __future__ import annotations

import re

from common.config import DYNAMIC_WEIGHTING_CONFIG

_IDENTIFIER_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_GREET_KO_RE = re.compile(
    r"(?:안녕(?:하세요|합니다|하십니까|해요|야|요|!|\?|\.|$|\s)"
    r"|반가워(?:요|해요|!|\?|\.|$|\s)"
    r"|누구(?:세요|입니까|이에요|예요|입니다|야|요|!|\?|\.|$|\s))"
)
_GREET_LATIN_RE = re.compile(r"\b(?:hi|hello)(?![\w-])", re.IGNORECASE)
_GREET_THERE_RE = re.compile(r"\bthere\b", re.IGNORECASE)
_GREET_LONG_TIME_RE = re.compile(r"오랜만(?:이에요|입니다|예요|야|요|!|\?|\.|$|\s)?")


def _has_content(text: str) -> bool:
    """Return True when text still contains a Unicode letter or number.

    ``str.isalnum`` covers scripts beyond the ASCII/Korean/CJK ranges that the
    former regex knew about, while punctuation-only remainders stay empty.
    """
    return any(char.isalnum() for char in text)


def is_greeting_only(query: str) -> bool:
    """Return True only when no document/query content remains after greetings.

    Korean stems require greeting endings and Latin stems require word
    boundaries. Every greeting and content-free filler is removed before the
    remaining text is checked, so both ``which?`` and ``hi CM3?`` stay RAG
    queries while long forms such as ``hello there`` remain general chat.
    """
    greet_match = _GREET_KO_RE.search(query) or _GREET_LATIN_RE.search(query)
    if greet_match is None:
        return False
    rest = _GREET_KO_RE.sub(" ", query)
    rest = _GREET_LATIN_RE.sub(" ", rest)
    rest = _GREET_THERE_RE.sub(" ", rest)
    rest = _GREET_LONG_TIME_RE.sub(" ", rest)
    return not _has_content(rest)


# 맥락 의존(지시/대명사) 신호 — query condensation 게이트.
# 한국어 지시어는 조사 결합("그거에", "이것들")이 일반적이라 단어 경계 대신
# 부분 문자열로 매칭하고, 라틴 대명사는 오탐(리터럴 단어 안의 "it" 등) 방지를
# 위해 단어 경계를 필수로 한다.
_ANAPHORA_KO_RE = re.compile(
    r"그것|그거|그건|그 부분|거기|이것|이거|이건|저거|저건|저것"
)
_ANAPHORA_LATIN_RE = re.compile(
    r"\b(?:it|that|those|they|them)\b|aforementioned|above-mentioned",
    re.IGNORECASE,
)


def is_context_dependent(query: str) -> bool:
    """질의가 검색에 대화 맥락을 필요로 할 가능성이 있으면 True.

    대명사/지시어 신호만 본다 (생략형 후속 질의는 v1 범위 밖). 의도적으로
    재현(recall) 편향이다: 불필요한 압축(위양성)은 자기완결 질의를 그대로
    반환하는 LLM 호출 1회 비용에 그치지만, 맥락 의존 질의의 미탐지는 후속
    질의의 맥락 유실(검색 품질 저하)을 조용히 일으킨다. 분류 소유권은 이
    모듈 단일 출처이며 preprocess는 반드시 여기에 위임한다 (인라인 복사 금지).
    """
    if not query or not query.strip():
        return False
    return bool(_ANAPHORA_KO_RE.search(query) or _ANAPHORA_LATIN_RE.search(query))


def _is_bare_identifier(query: str) -> bool:
    """Return True for a single, whitespace-free technical identifier token.

    The configured keyword patterns only cover digits/versions/hex, so bare
    hyphenated terms such as ``vqvae-gan`` or ``vq-vae`` slip through. Those
    are still term lookups whose short answers are normal and should not
    trigger an expensive expansion regeneration. Multi-hyphen phrases like
    ``state-of-the-art`` are excluded to avoid treating ordinary compound
    words as term lookups.
    """
    q = query.strip()
    if not q or any(ch.isspace() for ch in q):
        return False
    if not 3 <= len(q) <= 24:
        return False
    if not _IDENTIFIER_RE.fullmatch(q):
        return False
    if any(ch.isdigit() for ch in q):
        return True
    if q.count("-") != 1:
        return False
    left, right = q.split("-")
    return len(left) >= 2 and len(right) >= 2


def is_keyword_heavy_query(query: str) -> bool:
    """Return True when the query is dominated by keyword/identifier patterns."""
    if not DYNAMIC_WEIGHTING_CONFIG.get("enabled", True):
        return False
    patterns = DYNAMIC_WEIGHTING_CONFIG.get("keyword_patterns", [])
    return any(re.search(pattern, query) for pattern in patterns)


def is_semantic_heavy_query(query: str) -> bool:
    """Return True when the query contains an explicit semantic-intent keyword."""
    if not DYNAMIC_WEIGHTING_CONFIG.get("enabled", True):
        return False
    keywords = DYNAMIC_WEIGHTING_CONFIG.get("semantic_keywords", [])
    return any(keyword in query for keyword in keywords)


def is_term_lookup_query(query: str) -> bool:
    """Keyword-heavy or bare identifier, but not semantic-heavy.

    Examples: ``cm3``, ``resnet50`` (keyword patterns) and ``vqvae-gan``,
    ``vq-vae`` (bare hyphenated identifiers) are term lookups. Semantic
    questions such as ``vqvae-gan이 뭔가요`` are not.
    """
    if is_semantic_heavy_query(query):
        return False
    return is_keyword_heavy_query(query) or _is_bare_identifier(query)
