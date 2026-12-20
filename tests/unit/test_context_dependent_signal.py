"""is_context_dependent (query-condensation gate) signal tests.

The classifier is the single owner of the "needs conversation context"
decision (mirroring the is_greeting_only ownership rule): preprocess must
delegate to it, and an inline copy of these patterns would drift. Pins the
Korean/Latin anaphora boundaries, the self-contained-query negatives, and
the config section that gates the condensation feature.
"""

from __future__ import annotations

import pytest

from common.config import QUERY_CONDENSATION_CONFIG
from common.query_signals import is_context_dependent


@pytest.mark.parametrize(
    "query",
    [
        # Korean demonstratives/anaphora (substring matching by design).
        "그거에 대해 더 설명해줘",
        "그것의 장점은 뭐야?",
        "그 부분 다시 정리해줘",
        "이거 어때?",
        "저건 뭐야",
        "거기 내용 요약해줘",
        # Latin pronouns (word-boundary matching).
        "does it work on windows?",
        "explain that in more detail",
        "what about those parameters?",
        "summarize the aforementioned method",
        "why are they faster?",
    ],
)
def test_anaphoric_queries_are_context_dependent(query: str) -> None:
    assert is_context_dependent(query) is True


@pytest.mark.parametrize(
    "query",
    [
        # Self-contained document questions.
        "What is CM3?",
        "Explain the Transformer architecture",
        "이 문서의 구조를 설명해줘",  # "이 문서" is self-referential, not anaphora
        "일반적인 문장입니다",
        "BM25 scoring principle",  # no pronoun token at all
        "cm3",
        "그림 3-2 meaning",  # "그" stem without a demonstrative token
        # Word-boundary discipline: "it" inside words must not fire.
        "literal interpretation",
        "shuttle worth?",
        # Empty/blank.
        "",
        "   ",
    ],
)
def test_self_contained_queries_are_not_context_dependent(query: str) -> None:
    assert is_context_dependent(query) is False


def test_config_section_is_loaded_and_defaults_on() -> None:
    assert isinstance(QUERY_CONDENSATION_CONFIG, dict)
    assert QUERY_CONDENSATION_CONFIG, (
        "config.yml must ship the query_condensation section"
    )
    assert QUERY_CONDENSATION_CONFIG.get("enabled", True) is True
    assert int(QUERY_CONDENSATION_CONFIG.get("max_history_messages", 0)) > 0
    assert QUERY_CONDENSATION_CONFIG.get("human_message_template")


class TestOwnershipGate:
    def test_classifier_patterns_live_only_in_query_signals(self):
        """No other src module may inline the anaphora decision (drift guard).

        Mirrors the greeting-signal ownership rule: the KO demonstrative
        pattern string must appear in exactly one production module.
        """
        import pathlib

        src_root = pathlib.Path(__file__).resolve().parents[2] / "src"
        needle = "그건|그 부분"
        owners = [
            path
            for path in src_root.rglob("*.py")
            if needle in path.read_text(encoding="utf-8")
        ]
        assert owners == [src_root / "common" / "query_signals.py"], (
            f"anaphora patterns leaked outside query_signals.py: {owners}"
        )
