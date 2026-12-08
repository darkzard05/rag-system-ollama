"""Malformed retriever score metadata must not crash retrieval.

Behavior under test: retrieve_and_rerank treats an unconvertible or
NaN ``score`` metadata value as the 0.0 rank-preserving fallback and
completes, instead of raising ValueError/TypeError from float().
"""

import math

from langchain_core.documents import Document

import core.retriever_factory as rf
from core.graph._retrieval import retrieve_and_rerank
from core.session import SessionManager


async def _run_case(monkeypatch, score: object, query: str = "alpha beta gamma"):
    SessionManager.reset()
    doc = Document(
        page_content="alpha beta gamma delta epsilon zeta eta theta",
        metadata={"score": score},
    )

    async def fake_bm25(bm25, q, k):
        return [doc]

    monkeypatch.setattr(rf, "search_bm25_with_scores", fake_bm25)
    state = {
        "input": query,
        "search_queries": [],
        "retry_count": 0,
        "is_cached": False,
        "intent": "rag",
        "query_embedding": None,
        "search_weights": {"bm25": 0.4, "faiss": 0.6},
    }
    config = {
        "configurable": {
            "bm25_retriever": object(),
            "faiss_retriever": None,
            "session_id": "score-robust",
            "thread_id": "score-robust",
        }
    }
    return await retrieve_and_rerank(state, config, writer=None)


def _assert_no_nan_scores(out: dict) -> None:
    # The rerank_score consumers read must be finite. (The original
    # ``score`` input echo may remain in metadata passthrough.)
    for d in out.get("relevant_docs") or []:
        value = d.metadata.get("rerank_score")
        assert not (isinstance(value, float) and math.isnan(value))


async def test_string_score_falls_back(monkeypatch) -> None:
    out = await _run_case(monkeypatch, "bad-score")
    assert out.get("relevant_docs")
    _assert_no_nan_scores(out)


async def test_list_score_falls_back(monkeypatch) -> None:
    out = await _run_case(monkeypatch, [1, 2])
    assert out.get("relevant_docs")
    _assert_no_nan_scores(out)


async def test_nan_score_falls_back(monkeypatch) -> None:
    out = await _run_case(monkeypatch, float("nan"), query="ab")
    assert out.get("relevant_docs")
    _assert_no_nan_scores(out)
