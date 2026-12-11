"""Keep top-k ranking stable on score ties.

The same tie-order bug shipped twice: the BM25 backend (``997ef44``) and the
semantic reranker (``52ea4bb``) both selected top-k with
``np.argsort(scores)[::-1]``. Reversing an ascending argsort also reverses the
indices of equal scores, so head candidates fall out of top-k on a tie even
though the caller asked for the first candidates. Every ranking site now calls
``common.ranking.top_k_indices``, which negates the scores and uses a stable
sort. This gate fails any direct ``argsort`` in ``src/`` outside that helper.
"""

from __future__ import annotations

import ast
import pathlib
import textwrap

import numpy as np

from common.ranking import top_k_indices

_SRC_ROOT = pathlib.Path(__file__).resolve().parents[2] / "src"
_HELPER = pathlib.Path("common") / "ranking.py"


def _argsort_violations(source: str) -> list[str]:
    """Return one message per direct ``argsort`` call in ``source``."""
    problems: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = func.attr if isinstance(func, ast.Attribute) else None
        if name == "argsort":
            problems.append(f"line {node.lineno}: direct argsort call")
    return problems


def test_no_ranking_site_calls_argsort_directly() -> None:
    problems: list[str] = []
    for path in _SRC_ROOT.rglob("*.py"):
        rel = path.relative_to(_SRC_ROOT)
        if rel == _HELPER:
            continue
        for problem in _argsort_violations(path.read_text(encoding="utf-8")):
            problems.append(f"{rel}: {problem}")
    assert not problems, (
        "Use common.ranking.top_k_indices(scores, k) instead of a local "
        "argsort — reversing an ascending argsort reorders score ties "
        f"({problems})"
    )


def test_top_k_indices_preserves_input_order_on_ties() -> None:
    # Equal scores must keep their original indices, in input order.
    assert np.array_equal(top_k_indices([0.5, 0.9, 0.5, 0.9], 2), [1, 3])
    assert np.array_equal(top_k_indices([0.5, 0.5, 0.5], 2), [0, 1])


def test_top_k_indices_orders_by_descending_score() -> None:
    assert np.array_equal(top_k_indices([0.1, 0.3, 0.2], 2), [1, 2])


def test_top_k_indices_handles_empty_and_nonpositive_k() -> None:
    assert top_k_indices([], 3).size == 0
    assert top_k_indices([0.1, 0.2], 0).size == 0
    assert top_k_indices([0.1, 0.2], -1).size == 0


def test_gate_rejects_the_pre_fix_implementations() -> None:
    """Both past implementations must fail the detector."""
    old_bm25 = textwrap.dedent(
        """
        top_k_indices = np.argsort(scores)[::-1][:k]
        """
    )
    old_reranker = textwrap.dedent(
        """
        ranked_indices = np.argsort(similarities)[::-1][:top_k]
        """
    )
    assert _argsort_violations(old_bm25)
    assert _argsort_violations(old_reranker)
