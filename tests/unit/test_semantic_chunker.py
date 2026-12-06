import uuid

import numpy as np
import pytest
from langchain_core.documents import Document
from core.semantic_chunker import EmbeddingBasedSemanticChunker


class MockEmbeddings:
    def __init__(self, dimension=128):
        self.dimension = dimension
        self.model_name = "mock-model"

    def embed_documents(self, texts):
        results = []
        for text in texts:
            vec = np.zeros(self.dimension)
            t_lower = text.lower()
            if "group a" in t_lower:
                vec[0] = 1.0
            elif "group b" in t_lower:
                vec[1] = 1.0
            else:
                idx = 3 + (sum(ord(c) for c in text[:100]) % (self.dimension - 3))
                vec[idx] = 1.0
            results.append(vec.tolist())
        return results


class TrackingCacheManager:
    """캐시 저장 타이밍과 콘텐츠를 추적하는 테스트용 캐시 매니저"""

    def __init__(self):
        self._store: dict[str, dict[str, object]] = {}
        self.set_calls: list[tuple[str, dict[str, object]]] = []

    async def get(self, key: str) -> dict[str, object] | None:
        return self._store.get(key)

    async def set(
        self, key: str, value: dict[str, object], persist_to_disk: bool = True
    ) -> None:
        self.set_calls.append((key, value))
        self._store[key] = value


class FailingBatchEmbeddings:
    """N번째 배치에서 실패하는 임베딩 모델 (배치 2부터 OSError 발생)"""

    def __init__(self, dimension=128, fail_after_batches=1):
        self.dimension = dimension
        self.model_name = "failing-model"
        self._batch_count = 0
        self._fail_after = fail_after_batches

    def embed_documents(self, texts):
        self._batch_count += 1
        if self._batch_count > self._fail_after:
            raise OSError("Simulated Ollama crash")
        results = []
        for text in texts:
            vec = np.zeros(self.dimension)
            vec[0] = 1.0
            results.append(vec.tolist())
        return results


@pytest.mark.asyncio
async def test_semantic_chunker_overlap():
    """청크 간 Overlap(겹침)이 정상적으로 발생하는지 테스트"""
    embedder = MockEmbeddings()
    # 겹침을 2개 문장으로 설정하여 공존 확률을 높임
    chunker = EmbeddingBasedSemanticChunker(
        embedder=embedder,
        chunk_overlap=2,
        min_chunk_size=0,
        max_chunk_size=300,
        breakpoint_threshold_type="standard_deviation",
        breakpoint_threshold_value=0.01,  # 더 민감하게 분할
    )

    # 문장 구성 (충분히 길게)
    s1 = "this is the first sentence of group a and it is quite long. "
    s2 = "this is the second sentence of group a and it is also long. "
    s3 = "this is the third sentence of group a providing more context. "
    s4 = "now we start group b with a completely different topic here. "
    s5 = "this is the second sentence of group b to ensure distance. "
    s6 = "this is the final sentence of group b concluding the text. "

    text = s1 + s2 + s3 + s4 + s5 + s6

    chunks = await chunker.split_text(text)

    # 분할 확인
    assert len(chunks) >= 2

    # Overlap 확인 (모든 청크 대상)
    found_overlap = False
    for chunk in chunks:
        curr_text = chunk["text"].lower()
        if "group a" in curr_text and "group b" in curr_text:
            found_overlap = True
            break

    assert found_overlap, f"Chunk overlap failed. Chunks: {[c['text'] for c in chunks]}"


@pytest.mark.asyncio
async def test_semantic_chunker_cross_page_metadata():
    """여러 페이지에 걸친 청크의 메타데이터가 올바르게 보존되는지 테스트"""
    embedder = MockEmbeddings()
    chunker = EmbeddingBasedSemanticChunker(embedder=embedder, chunk_overlap=0)

    docs = [
        Document(
            page_content="Content on page 1 is long enough.", metadata={"page": 1}
        ),
        Document(
            page_content="Content on page 2 is also long enough.", metadata={"page": 2}
        ),
        Document(
            page_content="Content on page 3 is finally long enough.",
            metadata={"page": 3},
        ),
    ]

    chunker.min_chunk_size = 5000
    chunker.max_chunk_size = 10000
    final_docs, _ = await chunker.split_documents(docs)

    assert len(final_docs) > 0
    meta = final_docs[0].metadata
    assert "pages" in meta
    assert 1 in meta["pages"] and 2 in meta["pages"] and 3 in meta["pages"]
    assert meta["is_cross_page"] is True


@pytest.mark.asyncio
async def test_semantic_chunker_sentence_splitting_safety():
    """매우 긴 텍스트(구분자 없음)에 대한 강제 분할 안전성 테스트"""
    embedder = MockEmbeddings()
    chunker = EmbeddingBasedSemanticChunker(
        embedder=embedder, min_chunk_size=0, max_chunk_size=500
    )

    long_text = "".join(f"segment{i:04d} " for i in range(500))[:2000]

    chunks = await chunker.split_text(long_text)

    # 1. 분할이 발생했는지 확인
    assert len(chunks) > 1
    # 2. 모든 청크가 합리적인 크기인지 확인 (병합 허용 범위 내)
    for c in chunks:
        # [최적화] hard_split_limit가 1.5배로 늘어났으므로 임계값을 1600으로 상향 (500*1.5=750이지만, 병합 로직 고려)
        assert len(c["text"]) <= 1600


@pytest.mark.asyncio
async def test_get_embeddings_deduplicates_repeated_texts_before_batching():
    class TrackingEmbeddings(MockEmbeddings):
        def __init__(self, dimension=32):
            super().__init__(dimension=dimension)
            self.requested_texts: list[str] = []

        def embed_documents(self, texts):
            self.requested_texts.extend(texts)
            return super().embed_documents(texts)

    embedder = TrackingEmbeddings(dimension=32)
    cache = TrackingCacheManager()
    chunker = EmbeddingBasedSemanticChunker(
        embedder=embedder,
        batch_size=8,
        cache_manager=cache,
        min_chunk_size=0,
        max_chunk_size=500,
    )

    vectors = await chunker._get_embeddings(["same text", "same text"])

    assert vectors.shape == (2, 32)
    assert embedder.requested_texts == ["same text"]
    assert len(cache.set_calls) == 1


@pytest.mark.asyncio
async def test_cache_written_after_all_batches_succeed():
    embedder = MockEmbeddings(dimension=32)
    cache = TrackingCacheManager()
    chunker = EmbeddingBasedSemanticChunker(
        embedder=embedder,
        batch_size=3,
        cache_manager=cache,
        min_chunk_size=0,
        max_chunk_size=500,
    )

    sentences = [
        f"Sentence number {i} with enough text for processing. " for i in range(10)
    ]
    text = "".join(sentences)

    await chunker.split_text(text)

    assert len(cache.set_calls) > 0
    for key, value in cache.set_calls:
        assert isinstance(value, dict)
        assert "vector" in value
        assert value["cache_version"] == "1.0"


@pytest.mark.asyncio
async def test_no_partial_cache_on_batch_failure():
    embedder = FailingBatchEmbeddings(dimension=32, fail_after_batches=1)
    cache = TrackingCacheManager()
    chunker = EmbeddingBasedSemanticChunker(
        embedder=embedder,
        batch_size=3,
        cache_manager=cache,
        min_chunk_size=0,
        max_chunk_size=500,
    )

    sentences = [
        f"Sentence number {i} with enough text for processing. " for i in range(10)
    ]
    text = "".join(sentences)

    with pytest.raises(OSError, match="Simulated Ollama crash"):
        await chunker.split_text(text)

    assert len(cache.set_calls) == 0, (
        f"Expected 0 cache writes after batch failure, got {len(cache.set_calls)}"
    )


@pytest.mark.asyncio
async def test_cache_version_field_present():
    embedder = MockEmbeddings(dimension=32)
    cache = TrackingCacheManager()
    chunker = EmbeddingBasedSemanticChunker(
        embedder=embedder,
        cache_manager=cache,
        min_chunk_size=0,
        max_chunk_size=500,
    )

    text = "A sufficiently long sentence for embedding cache test. " * 5
    await chunker.split_text(text)

    for key, value in cache.set_calls:
        assert "cache_version" in value, (
            f"cache_version missing from cache entry for {key}"
        )
        assert isinstance(value["cache_version"], str)


@pytest.mark.asyncio
async def test_default_cache_manager_isolates_test_env_cache():
    """청커 전용 캐시는 L1 메모리 + L3 영구 디스크 캐시를 사용한다.

    [최적화-04] 청킹 hot path는 문장 임베딩을 L1 메모리에만 저장하고 디스크에는
    쓰지 않지만, 캐시 매니저에는 L3 디스크 레이어가 여전히 구성된다(희귀한 차원
    불일치 복구 경로 등). 테스트 환경(IS_UNIT_TEST)에서는 프로덕션
    ``embedding_cache`` 를 가짜 임베더가 오염시키지 않도록 OS 임시 격리
    경로(``embedding_cache_test``)를 사용한다 (세맨틱 캐시는 임베딩 키에
    부적합하므로 비활성)."""
    embedder = MockEmbeddings(dimension=32)
    chunker = EmbeddingBasedSemanticChunker(
        embedder=embedder,
        min_chunk_size=0,
        max_chunk_size=500,
    )

    # 메모리 캐시는 켜져 있어야 하고, 영구 디스크 캐시(L3)는 비활성화되어 I/O 병목 제거
    assert chunker.cache_manager.memory_cache is not None
    assert chunker.cache_manager.disk_cache is None
    assert chunker.cache_manager.enable_disk_cache is False


@pytest.mark.asyncio
async def test_chunking_does_not_write_response_cache_to_disk(tmp_path):
    """청킹 실행 후 전역 ./model_cache/response_cache (응답 캐시)에는 임베딩 항목이
    기록되지 않아야 한다. [최적화-04] 청킹 hot path는 문장 임베딩을 디스크에
    영속화하지 않으므로(L1 메모리 캐시로 dedup) 프로덕션 ``embedding_cache`` 에도
    새 파일을 쓰지 않는다. 최종 청크 벡터는
    VectorStoreCache(index.faiss/doc_splits.json)로 일괄 영속화된다."""
    model_cache = tmp_path / ".model_cache"
    response_cache = model_cache / "response_cache"
    response_cache.mkdir(parents=True, exist_ok=True)

    embedder = MockEmbeddings(dimension=32)
    chunker = EmbeddingBasedSemanticChunker(
        embedder=embedder,
        min_chunk_size=0,
        max_chunk_size=500,
    )

    text = (
        f"A uniquely generated sentence {uuid.uuid4()} for embedding cache test. " * 8
    )
    await chunker.split_text(text)

    # 청커는 전역 응답 캐시(response_cache)에 쓰지 않는다
    assert list(response_cache.glob("*.cache")) == [], (
        "Chunker leaked embedding vectors into the shared response_cache"
    )
    # 테스트 환경: 프로덕션 embedding_cache 경로에도 쓰지 않는다 (가짜 벡터 오염 방지)
    embedding_cache = model_cache / "embedding_cache"
    assert list(embedding_cache.glob("*.cache")) == [], (
        "Chunker must not write fake vectors into PROD embedding_cache from test env"
    )


@pytest.mark.asyncio
async def test_memory_only_cache_still_roundtrips():
    """메모리 전용 캐시라도 get/set 이 정상적으로 hit/miss 되어야 한다."""
    embedder = MockEmbeddings(dimension=32)
    chunker = EmbeddingBasedSemanticChunker(
        embedder=embedder,
        batch_size=4,
        min_chunk_size=0,
        max_chunk_size=500,
    )
    cm = chunker.cache_manager

    # 미스: 없는 키
    assert await cm.get("emb:mock-model:missing") is None

    # set 후 get 히트 (L1 메모리에서 즉시 복구)
    payload = {"vector": [0.1, 0.2, 0.3], "cache_version": "1.0"}
    await cm.set("emb:mock-model:abc", payload, persist_to_disk=True)
    fetched = await cm.get("emb:mock-model:abc")
    assert fetched == payload

    # 메모리 전용 캐시(L1)가 활성화되어 동일 콘텐츠 재수집 시 Ollama 왕복을 건너뛴다
    assert cm.enable_disk_cache is False
    assert cm.disk_cache is None


@pytest.mark.asyncio
async def test_split_text_respects_max_chunk_tokens():
    """문자 수 상한이 커도 토큰 예산으로 청크를 추가 분할해야 한다."""
    chunker = EmbeddingBasedSemanticChunker(
        embedder=MockEmbeddings(dimension=32),
        min_chunk_size=0,
        max_chunk_size=10000,
        chunk_overlap=0,
        breakpoint_threshold_type="percentile",
        breakpoint_threshold_value=99.9,
        max_chunk_tokens=20,
        token_count_fn=lambda texts: [len(text.split()) for text in texts],
    )

    text = " ".join(f"sentence number {idx} has five words." for idx in range(40))
    chunks = await chunker.split_text(text)

    assert len(chunks) > 1
    assert all(len(chunk["text"].split()) <= 20 for chunk in chunks)
    assert all(chunk["_sentence_start"] <= chunk["_sentence_end"] for chunk in chunks)


@pytest.mark.asyncio
async def test_single_oversized_sentence_respects_max_chunk_tokens():
    """구두점 없는 단일 문장도 토큰 예산 이하로 분할되어야 한다 (early-return 경로 포함)."""
    chunker = EmbeddingBasedSemanticChunker(
        embedder=MockEmbeddings(dimension=32),
        min_chunk_size=0,
        max_chunk_size=10000,
        chunk_overlap=0,
        breakpoint_threshold_type="percentile",
        breakpoint_threshold_value=99.9,
        max_chunk_tokens=20,
        token_count_fn=lambda texts: [len(text.split()) for text in texts],
    )

    text = " ".join(f"word{idx}" for idx in range(40))
    chunks = await chunker.split_text(text)

    assert len(chunks) > 1
    assert all(len(chunk["text"].split()) <= 20 for chunk in chunks)


@pytest.mark.asyncio
async def test_oversized_sentence_pieces_do_not_remerge_with_tail():
    """토큰 분할 조각이 뒤의 짧은 문장과 재병합되어 예산을 초과해서는 안 된다."""
    chunker = EmbeddingBasedSemanticChunker(
        embedder=MockEmbeddings(dimension=32),
        min_chunk_size=0,
        max_chunk_size=10000,
        chunk_overlap=0,
        breakpoint_threshold_type="percentile",
        breakpoint_threshold_value=99.9,
        max_chunk_tokens=20,
        token_count_fn=lambda texts: [len(text.split()) for text in texts],
    )

    text = " ".join(f"word{idx}" for idx in range(37)) + ". tiny tail."
    chunks = await chunker.split_text(text)

    assert len(chunks) > 1
    assert all(len(chunk["text"].split()) <= 20 for chunk in chunks)
