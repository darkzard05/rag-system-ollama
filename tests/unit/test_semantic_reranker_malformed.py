"""Semantic reranker must survive malformed embedder/metadata shapes.

Behavior under test: an embedder returning fewer vectors than texts
falls back to zero vectors for the missing documents, and a scalar
``embedding_vector`` metadata entry is treated as a cache miss and
recomputed — rerank returns scores instead of raising.
"""

import pytest
from langchain_core.documents import Document

from core.async_reranker import (
    AsyncSemanticReranker,
    _doc_emb_cache,
    _get_cached_emb,
    _text_hash,
)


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


class _NoneDocsEmbedder:
    model = "fake-model-none-docs"

    def embed_query(self, q):
        return [1.0, 0.0]

    def embed_documents(self, texts):
        return None


class _RaisingDocsEmbedder:
    model = "fake-model-raising-docs"

    def embed_query(self, q):
        return [1.0, 0.0]

    def embed_documents(self, texts):
        raise RuntimeError("embedder down")


class _NoneVecEmbedder:
    model = "fake-model-none-vec"

    def embed_query(self, q):
        return [1.0, 0.0]

    def embed_documents(self, texts):
        return [None for _ in texts]


class _WrongDimEmbedder:
    model = "fake-model-wrong-dim"

    def embed_query(self, q):
        return [1.0, 0.0, 0.0]

    def embed_documents(self, texts):
        return [[1.0, 0.0] for _ in texts]


class _NanEmbedder:
    model = "fake-model-nan"

    def embed_query(self, q):
        return [float("nan"), 0.0]

    def embed_documents(self, texts):
        return [[float("nan"), float("inf")] for _ in texts]


class _RaisingQueryEmbedder:
    model = "fake-model-raising-query"

    def embed_query(self, q):
        raise RuntimeError("query embedder down")

    def embed_documents(self, texts):
        return [[1.0, 0.0] for _ in texts]


def _assert_finite(scores) -> None:
    assert all(
        isinstance(s, float) and s == s and abs(s) != float("inf") for s in scores
    )


async def test_malformed_embedder_outputs_never_crash_rerank() -> None:
    docs = [Document(page_content="hello world document")]
    for embedder in (
        _NoneDocsEmbedder(),
        _RaisingDocsEmbedder(),
        _NoneVecEmbedder(),
        _WrongDimEmbedder(),
        _NanEmbedder(),
        _RaisingQueryEmbedder(),
    ):
        _doc_emb_cache.clear()
        reranker = AsyncSemanticReranker(embedder)
        out, scores = await reranker.rerank(docs, "query")
        assert len(out) == 1
        _assert_finite(scores)


async def test_string_metadata_vector_recomputes() -> None:
    _doc_emb_cache.clear()
    reranker = AsyncSemanticReranker(_NormalEmbedder())
    doc = Document(
        page_content="another document here",
        metadata={
            "embedding_vector": ["a", "b"],
            "embedding_text_hash": _text_hash("another document here"),
        },
    )

    out, scores = await reranker.rerank([doc], "query")

    assert len(out) == 1
    _assert_finite(scores)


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


class _FirstBatchFailsEmbedder:
    model = "fake-model-batch-fail"

    def embed_query(self, q):
        return [1.0, 0.0]

    def embed_documents(self, texts):
        if texts == ["alpha unique text"]:
            raise RuntimeError("simulated batch failure")
        return [[1.0, 0.0] for _ in texts]


async def test_failed_batch_keeps_vectors_aligned_and_cache_clean() -> None:
    """A failed first batch must not shift later vectors onto earlier docs.

    With batch_size=1 the alpha batch raises and the beta batch succeeds.
    Alpha falls back to the zero vector with nothing stamped or cached;
    beta keeps its own vector, and alpha's text hash stays out of the
    module cache instead of being poisoned with beta's vector.
    """
    _doc_emb_cache.clear()
    docs = [
        Document(page_content="alpha unique text", metadata={}),
        Document(page_content="beta unique text", metadata={}),
    ]
    reranker = AsyncSemanticReranker(_FirstBatchFailsEmbedder(), batch_size=1)

    vecs = await reranker._get_doc_embeddings(list(docs), dim=2)

    assert vecs[0].tolist() == [0.0, 0.0]
    assert vecs[1].tolist() == [1.0, 0.0]
    assert "embedding_vector" not in docs[0].metadata
    assert docs[1].metadata["embedding_vector"] == [1.0, 0.0]
    assert _get_cached_emb("alpha unique text", model="fake-model-batch-fail") is None
    assert _get_cached_emb("beta unique text", model="fake-model-batch-fail") == [
        1.0,
        0.0,
    ]
