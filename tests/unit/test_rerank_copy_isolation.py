"""Copy isolation for rerank/aggregation and fallback-reranker keying.

rerank() must never mutate caller (potentially pool-shared) Documents,
AggregatedResult.metadata must not alias the source result dict, and the
semantic fallback reranker must follow the current embedder instead of
capturing the first one forever.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

import core.async_reranker as ar
from core.async_reranker import AsyncSemanticReranker
from core.model_loader import ModelManager
from core.search_aggregator import AggregationStrategy, SearchResultAggregator


class _FakeEmbeddings(Embeddings):
    model = "fake-model-x"

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0] if text == "q-one" else [0.0, 1.0]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] if t == "alpha" else [0.0, 1.0] for t in texts]


@pytest.mark.asyncio
async def test_semantic_rerank_does_not_mutate_caller_documents() -> None:
    docs = [
        Document(page_content="alpha", metadata={"page": 1}),
        Document(page_content="beta", metadata={"page": 2}),
    ]
    before = [dict(d.metadata) for d in docs]
    reranker = AsyncSemanticReranker(_FakeEmbeddings())

    ranked, scores = await reranker.rerank(docs, "q-one", top_k=2)
    assert len(ranked) == 2
    assert scores
    assert [d.metadata for d in docs] == before
    # Tags land on the returned copies only.
    assert all("rerank_score" in d.metadata for d in ranked)


def test_aggregated_metadata_does_not_alias_source() -> None:
    src_meta = {"page": 3, "score": 0.5}
    result = SimpleNamespace(
        doc_id="d1", content="hello", score=0.5, metadata=src_meta, node_id="faiss"
    )
    agg = SearchResultAggregator()
    results, _metrics = agg.aggregate_results(
        {"faiss": [result]}, AggregationStrategy.DEDUP_CONTENT
    )

    results[0].metadata["polluted"] = True
    assert results[0].metadata is not src_meta
    assert "polluted" not in src_meta


@pytest.mark.asyncio
async def test_fallback_reranker_follows_embedder_switch(monkeypatch) -> None:
    emb_a = _FakeEmbeddings()
    emb_b = _FakeEmbeddings()
    state: dict[str, object] = {"emb": emb_a, "delay": 0.0}

    async def fake_get_embedder(cls, model_name=None):
        if state["delay"]:
            await asyncio.sleep(float(state["delay"]))  # type: ignore[arg-type]
        return state["emb"]

    monkeypatch.setattr(ModelManager, "get_embedder", classmethod(fake_get_embedder))
    monkeypatch.setattr(ar, "_semantic_fallback_reranker", None)

    first = await ar._get_semantic_fallback_reranker()
    assert first.embedder is emb_a

    state["emb"] = emb_b
    second = await ar._get_semantic_fallback_reranker()
    assert second is not first
    assert second.embedder is emb_b

    # Concurrent first use after a reset still creates exactly one instance.
    monkeypatch.setattr(ar, "_semantic_fallback_reranker", None)
    state["delay"] = 0.2
    ra, rb = await asyncio.gather(
        ar._get_semantic_fallback_reranker(),
        ar._get_semantic_fallback_reranker(),
    )
    assert ra is rb
