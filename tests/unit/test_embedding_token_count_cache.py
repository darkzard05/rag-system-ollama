"""``_embedding_token_counts`` memoization contract.

The overflow chunking path recounts the same sentence/chunk texts up to
three times per ingest (budget split, enforce, finalize). Token counts are
a pure function of the text for a fixed tokenizer, so repeats must be
served from a bounded cache instead of re-tokenizing — and a tokenizer
swap must invalidate the cache instead of leaking stale counts.
"""

from __future__ import annotations

import threading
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


def test_stale_capture_cannot_roll_back_completed_swap(monkeypatch):
    """A thread delayed inside the tokenizer factory keeps its old
    generation and must not clear/rebind a swap another thread finished
    (interrogate scenario-5 pin)."""

    class FastTok:
        def __init__(self, per_char: int) -> None:
            self.per_char = per_char
            self.calls: list[list[str]] = []

        def __call__(self, texts, add_special_tokens=False):
            self.calls.append(list(texts))
            return {"input_ids": [[0] * (len(t) * self.per_char) for t in texts]}

    # Globals are patched (not mutated in place) so the test restores them —
    # a direct clear/rebind leaked cache state into later tests (isolation
    # class: same as the thread-shared key namespace fixed in 3992d3d).
    monkeypatch.setattr(chunking, "_token_count_cache", {})
    monkeypatch.setattr(chunking, "_token_count_cache_tokenizer", None)  # type: ignore[attr-defined]
    monkeypatch.setattr(chunking, "_token_capture_generation", 0)  # type: ignore[attr-defined]
    t_a, t_b = FastTok(1), FastTok(3)
    delay = threading.Event()
    in_factory = threading.Event()
    state = {"mode": "A"}

    def fake_hf() -> Any:
        if state["mode"] == "A":
            # Deterministic handoff: the main thread waits until the stale
            # thread is INSIDE the factory, instead of guessing with sleep.
            in_factory.set()
            delay.wait(timeout=5)
            return t_a
        return t_b

    monkeypatch.setattr(chunking, "_hf_embedding_tokenizer", fake_hf)
    result_a: dict[str, Any] = {}

    def call_a() -> None:
        result_a["v"] = chunking._embedding_token_counts(["hello"])

    thread = threading.Thread(target=call_a)
    thread.start()
    assert in_factory.wait(timeout=5), "stale thread never reached the factory"
    state["mode"] = "B"
    assert chunking._embedding_token_counts(["hello"]) == [15]
    assert chunking._token_count_cache_tokenizer is t_b  # type: ignore[attr-defined]
    delay.set()
    thread.join(timeout=5)
    # The stale thread returns its own (old) counts but must not rebind.
    assert result_a["v"] == [5]
    assert chunking._token_count_cache_tokenizer is t_b  # type: ignore[attr-defined]
    assert chunking._token_count_cache.get("hello") == 15  # type: ignore[attr-defined]
    calls_before = len(t_b.calls)
    assert chunking._embedding_token_counts(["hello"]) == [15]
    assert len(t_b.calls) == calls_before


def test_fallback_counts_not_cached_under_raising_tokenizer(monkeypatch):
    """Same-object recovery must expose a wrongly cached fallback.

    The first version of this test swapped in a *different* tokenizer
    object for the second call, so the identity-clear alone made it pass
    even if fallbacks were cached. The contract is about the same
    tokenizer recovering: a flaky tokenizer that raises once and then
    works must yield real counts on the second call.
    """

    class FlakyTokenizer:
        def __init__(self) -> None:
            self.calls = 0

        def __call__(self, texts, add_special_tokens=False):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("transient boom")
            return {"input_ids": [[0] * len(t) for t in texts]}

    flaky = FlakyTokenizer()
    _install(monkeypatch, flaky)
    counts = chunking._embedding_token_counts(["hello world"])
    # rough fallback path still yields a positive count.
    assert counts[0] > 0

    assert chunking._embedding_token_counts(["hello world"]) == [11]
    assert flaky.calls == 2
