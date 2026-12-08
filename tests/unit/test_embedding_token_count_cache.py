"""``_embedding_token_counts`` memoization contract.

The overflow chunking path recounts the same sentence/chunk texts up to
three times per ingest (budget split, enforce, finalize). Token counts are
a pure function of the text for a fixed tokenizer, so repeats must be
served from a bounded cache instead of re-tokenizing — and a tokenizer
swap must invalidate the cache instead of leaking stale counts.
"""

from __future__ import annotations

from typing import Any

from core import chunking


class _CountingTokenizer:
    """Fake HF tokenizer that records every batch it is asked to encode."""

    def __init__(self, per_char: int = 1) -> None:
        self.calls: list[list[str]] = []
        self.per_char = per_char

    def __call__(
        self, texts: list[str], add_special_tokens: bool = False
    ) -> dict[str, list[list[int]]]:
        self.calls.append(list(texts))
        return {"input_ids": [[0] * (len(t) * self.per_char) for t in texts]}


def _install(monkeypatch: Any, tokenizer: Any) -> None:
    monkeypatch.setattr(chunking, "_hf_embedding_tokenizer", lambda: tokenizer)


def test_repeated_texts_are_tokenized_once(monkeypatch):
    fake = _CountingTokenizer()
    _install(monkeypatch, fake)

    first = chunking._embedding_token_counts(["alpha beta", "gamma"])
    second = chunking._embedding_token_counts(["alpha beta", "gamma", "delta"])

    assert first == [10, 5]
    assert second == [10, 5, 5]
    # Only the first sight of each text reaches the tokenizer.
    assert fake.calls == [["alpha beta", "gamma"], ["delta"]]


def test_duplicates_within_one_batch_are_tokenized_once(monkeypatch):
    fake = _CountingTokenizer()
    _install(monkeypatch, fake)

    counts = chunking._embedding_token_counts(["same", "other", "same"])

    assert counts == [4, 5, 4]
    assert fake.calls == [["same", "other"]]


def test_tokenizer_swap_invalidates_cache(monkeypatch):
    first_fake = _CountingTokenizer(per_char=1)
    _install(monkeypatch, first_fake)
    assert chunking._embedding_token_counts(["abc"]) == [3]

    second_fake = _CountingTokenizer(per_char=2)
    _install(monkeypatch, second_fake)
    assert chunking._embedding_token_counts(["abc"]) == [6]
    assert second_fake.calls == [["abc"]]


def test_fallback_counts_not_cached_under_raising_tokenizer(monkeypatch):
    class RaisingTokenizer:
        def __call__(self, texts, add_special_tokens=False):
            raise RuntimeError("boom")

    _install(monkeypatch, RaisingTokenizer())
    counts = chunking._embedding_token_counts(["hello world"])
    # rough fallback path still yields a positive count.
    assert counts[0] > 0

    fake = _CountingTokenizer(per_char=1)
    _install(monkeypatch, fake)
    assert chunking._embedding_token_counts(["hello world"]) == [11]
