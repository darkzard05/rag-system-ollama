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
