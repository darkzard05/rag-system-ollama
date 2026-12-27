"""Shared ranking and score helpers.

Top-k selection is one supported operation so every retriever/reranker
orders equal scores the same way. ``np.argsort(scores)[::-1]`` reverses the
indices of equal scores, so the last-inserted candidate wins a tie and head
candidates fall out of top-k. Both the BM25 backend (``997ef44``) and the
semantic reranker (``52ea4bb``) shipped that bug; a stable descending sort
keeps corpus/input order on ties.

Malformed score/coercion handling is likewise one supported operation:
``safe_score`` owns every score/confidence conversion (see its docstring).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np


def safe_score(raw: Any) -> float:
    """Convert a score/confidence to float, mapping None/invalid/NaN to 0.0.

    Scores and confidences arrive from boundaries that cannot be trusted to
    be well-formed: retriever metadata (``score``), reranker output
    (``rerank_score``), LLM JSON (``confidence``), and persisted caches.
    Hand-rolled ``float()`` over those values raises on ``None``/strings and
    lets NaN through — NaN comparisons are always False, so it also breaks
    every threshold check downstream (``d9fe0ea`` and ``e20daaa`` each fixed
    such sites one at a time inside the graph package; the raw coercions in
    ``rag_core`` and the UI status line kept the class alive until this
    owner existed). This helper is the only coercion path; gate:
    ``tests/unit/test_safe_score_gate.py``.

    ``inf`` is a valid float and passes through unchanged; confidence ranges
    are clamped separately by ``AnswerStructure`` (ge=0, le=1) and the
    query-cache writer. Producers that convert their own freshly computed
    values (FlashRank passages, bm25s score arrays) do not use this helper —
    it guards metadata/LLM/cache lookups, not library-returned floats.
    """
    if raw is None:
        return 0.0
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return 0.0
    return 0.0 if val != val else val  # NaN 방어 (val != val is True for NaN)


def top_k_indices(scores: Sequence[float] | np.ndarray, k: int) -> np.ndarray:
    """Return indices of the ``k`` highest scores, stable on ties.

    Ties keep their original index order (corpus order for retrieval, input
    order for reranking) because the sort is stable and the negation keeps
    the comparator descending. Callers that need an explicit tie-break must
    encode it in ``scores`` instead of relying on the sort direction.
    """
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError("scores must be one-dimensional")
    if k <= 0 or values.size == 0:
        return np.empty(0, dtype=np.intp)
    return np.argsort(-values, kind="stable")[: int(k)]
