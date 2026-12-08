"""Semantic reranker must survive malformed embedder/metadata shapes.

Behavior under test: an embedder returning fewer vectors than texts
falls back to zero vectors for the missing documents, and a scalar
``embedding_vector`` metadata entry is treated as a cache miss and
recomputed — rerank returns scores instead of raising.
"""

import pytest
from langchain_core.documents import Document

from core.async_reranker import AsyncSemanticReranker, _doc_emb_cache, _text_hash


class _ShortEmbedder:
    model = "fake-model-short"

    def embed_query(self, q):
        return [1.0, 0.0]

    def embed_documents(self, texts):
        return []


class _NormalEmbedder:
    model = "fake-model-normal"

    def embed_query(self, q):
        return [1.0, 0.0]

    def embed_documents(self, texts):
        return [[1.0, 0.0] for _ in texts]


async def test_short_embed_documents_returns_zero_fallback_scores() -> None:
    _doc_emb_cache.clear()
    reranker = AsyncSemanticReranker(_ShortEmbedder())
    docs = [
        Document(page_content="hello world document"),
        Document(page_content="another document here"),
    ]

    out, scores = await reranker.rerank(docs, "query")

    assert len(out) == 2
    assert scores == [0.0, 0.0]


async def test_scalar_embedding_vector_metadata_recomputes() -> None:
    _doc_emb_cache.clear()
    reranker = AsyncSemanticReranker(_NormalEmbedder())
    doc = Document(
        page_content="another document here",
        metadata={
            "embedding_vector": 123,
            "embedding_text_hash": _text_hash("another document here"),
        },
    )

    out, scores = await reranker.rerank([doc], "query")

    assert len(out) == 1
    assert scores[0] == pytest.approx(1.0)
