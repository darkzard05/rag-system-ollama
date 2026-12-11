"""Shared ranking helpers.

Top-k selection is one supported operation so every retriever/reranker
orders equal scores the same way. ``np.argsort(scores)[::-1]`` reverses the
indices of equal scores, so the last-inserted candidate wins a tie and head
candidates fall out of top-k. Both the BM25 backend (``997ef44``) and the
semantic reranker (``52ea4bb``) shipped that bug; a stable descending sort
keeps corpus/input order on ties.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np


def top_k_indices(scores: Sequence[float] | np.ndarray | Any, k: int) -> np.ndarray:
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
