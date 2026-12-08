"""``RERANKER_ONNX_INTRA_OP_THREADS`` must respect logical CPU count.

More ONNX threads than logical cores oversubscribes the pool and slows
rerank down (measured, affinity-pinned: 4 cores -> 12 threads is +13%
vs 8 threads; 2 cores -> 12 threads is +8% vs 8). The configured value
is a ceiling; the bound clamps it to ``os.cpu_count()``.
"""

from __future__ import annotations

import pytest

from common import config as cfg


def test_threads_clamped_to_cpu_count(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cfg.os, "cpu_count", lambda: 4)
    assert cfg._reranker_threads() == 4


def test_threads_below_cpu_count_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cfg.os, "cpu_count", lambda: 16)
    assert cfg._reranker_threads() == 12


def test_threads_at_least_one(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cfg.os, "cpu_count", lambda: None)
    assert cfg._reranker_threads() >= 1
