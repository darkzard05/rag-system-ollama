"""The reranker singleton must rekey when its inputs change.

Behavior under test: get_async_reranker keeps returning one instance
while the engine setting and embedder stay the same, but rebuilds
when the embedding model is swapped (semantic mode) or the engine
setting flips at runtime (settings UI).
"""

import core.async_reranker as ar
import core.model_loader as ml
from core.async_reranker import (
    AsyncCrossEncoderReranker,
    AsyncSemanticReranker,
    get_async_reranker,
)


class _FakeEmbedder:
    def __init__(self, name: str) -> None:
        self.model = name

    def embed_query(self, text: str):
        return [0.0, 1.0]

    def embed_documents(self, texts):
        return [[0.0, 1.0]] * len(texts)


async def test_semantic_reranker_rekeys_on_embedder_swap(monkeypatch):
    emb_a, emb_b = _FakeEmbedder("model-A"), _FakeEmbedder("model-B")
    state = {"emb": emb_a}

    async def fake_get_embedder(model_name=None, **kwargs):
        return state["emb"]

    monkeypatch.setattr(
        ml.ModelManager, "get_embedder", staticmethod(fake_get_embedder)
    )
    monkeypatch.setattr(ar, "RERANKER_ENGINE", "semantic")
    monkeypatch.setattr(ar, "_async_reranker", None)

    r1 = await get_async_reranker()
    assert isinstance(r1, AsyncSemanticReranker)
    assert r1.embedder is emb_a
    assert await get_async_reranker() is r1

    state["emb"] = emb_b
    r2 = await get_async_reranker()

    assert r2 is not r1
    assert isinstance(r2, AsyncSemanticReranker)
    assert r2.embedder is emb_b


async def test_reranker_rebuilds_on_engine_switch(monkeypatch):
    emb = _FakeEmbedder("model-A")

    async def fake_get_embedder(model_name=None, **kwargs):
        return emb

    monkeypatch.setattr(
        ml.ModelManager, "get_embedder", staticmethod(fake_get_embedder)
    )
    monkeypatch.setattr(ar, "RERANKER_ENGINE", "semantic")
    monkeypatch.setattr(ar, "_async_reranker", None)

    r_semantic = await get_async_reranker()
    assert isinstance(r_semantic, AsyncSemanticReranker)

    monkeypatch.setattr(ar, "RERANKER_ENGINE", "flashrank")
    r_cross = await get_async_reranker()
    assert isinstance(r_cross, AsyncCrossEncoderReranker)
    assert ar.get_active_rerank_engine() == "flashrank"

    monkeypatch.setattr(ar, "RERANKER_ENGINE", "semantic")
    r_back = await get_async_reranker()
    assert isinstance(r_back, AsyncSemanticReranker)
    assert r_back.embedder is emb
    assert ar.get_active_rerank_engine() == "semantic"
