"""
비동기 네이티브 리랭커: 스레드 풀 없이 async/await로 직접 처리.
내부적으로 배치 임베딩 + 코사인 유사도 벡터 연산만 수행하므로 GIL 해제 불필요.
"""

import asyncio
import hashlib
import logging
from collections import OrderedDict
from typing import Any

import numpy as np
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from common.config import RERANKER_ENGINE, RERANKER_MAX_LENGTH, RERANKER_MODEL_NAME
from common.ranking import top_k_indices as rank_top_k_indices
from common.similarity import cosine_similarity_batch

logger = logging.getLogger(__name__)

# Module-level document embedding cache: text_hash → embedding_vector list
# LRU eviction at 1024 entries; 768-dim float32 ≈ 3KB/entry → ~3.1MB at cap.
_doc_emb_cache: OrderedDict[str, list[float]] = OrderedDict()
_DOC_EMB_CACHE_MAX = 1024

# 쿼리 임베딩 캐시 상한 (고유 쿼리 수만큼 무한 누적 방지 — R3b-07)
_QUERY_EMB_CACHE_MAX = 512

# FlashRank 점수 캐시 상한: (정규화 쿼리, 모델, 후보 해시 순서, max_length) →
# 원본 후보 순서의 점수 목록. 동일 쿼리/후보 재요청 시 ONNX 추론을 건너뛴다.
RerankScoreKey = tuple[str, str, tuple[str, ...], int]
_SCORE_CACHE_MAX = 128

# get_async_reranker가 마지막으로 활성화한 리랭커 엔진. rerank_score의 스케일
# (FlashRank sigmoid vs bi-encoder 코사인)을 결정하므로 grade short-circuit 임계값 분기에 사용된다 (R3b-02).
_rerank_engine_active: str = (
    "semantic" if RERANKER_ENGINE == "semantic" else "flashrank"
)


def get_active_rerank_engine() -> str:
    """현재 활성 리랭커 엔진을 반환합니다 ("semantic" | "flashrank")."""
    return _rerank_engine_active


def _set_active_engine(engine: str) -> None:
    global _rerank_engine_active
    _rerank_engine_active = engine


def _copy_document(doc: Document) -> Document:
    """메타데이터 dict가 분리된 복사본. 원본(풀 공유 가능)을 변이하지 않는다."""
    return Document(
        page_content=doc.page_content,
        metadata=dict(doc.metadata),
        id=doc.id,
    )


def _text_hash(text: str) -> str:
    return hashlib.md5(
        " ".join(text.split()).encode("utf-8"), usedforsecurity=False
    ).hexdigest()


def _embedder_cache_namespace(embedder: Any) -> str:
    """캐시 키 모델 네임스페이스 — present-but-None인 ``.model``은 누락 취급.

    HF 래퍼 체인은 ``model_name``만 노출하고 ``.model`` 속성이 ``None``으로
    존재하므로 ``getattr(..., "model", fallback)`` 기본값으로는 폴백이 닿지
    않아 전 모델이 ``"None:"`` 슬롯을 공유했다 (round-2 interrogate pin).
    ``pipeline_builder._embedder_identity``와 같은 규칙이다.
    """
    for attr in ("model", "model_name"):
        value = getattr(embedder, attr, None)
        if isinstance(value, str) and value:
            return value
    return ""


def _get_cached_emb(
    text: str, model: str = "", text_hash: str | None = None
) -> list[float] | None:
    h_val = text_hash if text_hash is not None else _text_hash(text)
    h = f"{model}:{h_val}"
    if h in _doc_emb_cache:
        _doc_emb_cache.move_to_end(h)  # LRU refresh
        # Copy on the way out (round-3 interrogate pin): callers write the
        # returned list into doc.metadata, and mutating that alias used to
        # poison the shared module cache for every later rerank.
        return list(_doc_emb_cache[h])
    return None


def _set_cached_emb(
    text: str, vec: list[float], model: str = "", text_hash: str | None = None
) -> None:
    h_val = text_hash if text_hash is not None else _text_hash(text)
    h = f"{model}:{h_val}"
    _doc_emb_cache[h] = list(vec)
    _doc_emb_cache.move_to_end(h)
    if len(_doc_emb_cache) > _DOC_EMB_CACHE_MAX:
        _doc_emb_cache.popitem(last=False)


def _normalize_embedding(vec: Any, dim: int) -> np.ndarray | None:
    """임베딩 벡터를 1-D float32 배열로 정규화한다 (불가하면 None).

    임베더/메타데이터/캐시 어디에서 왔든 비수치·스칼라·차원 불일치는
    None으로 떨어뜨려 호출자가 폴백(재계산/영벡터)을 적용하게 한다.
    NaN/Inf 원소는 0으로 눌러 점수 NaN 전파를 막는다.
    """
    try:
        arr = np.asarray(vec, dtype="float32")
    except (TypeError, ValueError):
        return None
    if arr.ndim != 1 or arr.size == 0:
        return None
    if dim > 0 and arr.shape[0] != dim:
        return None
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


class AsyncSemanticReranker:
    """비동기 임베딩 기반 시맨틱 리랭커 (스레드 풀 미사용)."""

    def __init__(self, embedder: Embeddings, batch_size: int = 32):
        self.embedder = embedder
        self.batch_size = max(1, batch_size)
        self._query_emb_cache: OrderedDict[str, np.ndarray] = OrderedDict()

    async def rerank(
        self,
        documents: list[Document],
        query: str,
        top_k: int = 10,
    ) -> tuple[list[Document], list[float]]:
        """문서들을 쿼리와의 의미적 유사도로 재순위화합니다.

        입력 Document를 변이하지 않는다 — 복사본에 embedding/rerank 태그를
        쓰고 복사본을 반환한다 (풀 공유 Document 보호).
        """
        _set_active_engine("semantic")
        if not documents:
            return [], []

        documents = [_copy_document(doc) for doc in documents]
        try:
            query_vec = await self._get_query_embedding(query)
            doc_vecs = await self._get_doc_embeddings(
                documents, dim=int(query_vec.shape[0])
            )
            similarities = self._cosine_similarity_batch(query_vec, doc_vecs)
        except Exception:
            # A broken embedder must not take the whole query down:
            # degrade to the pre-rerank order with neutral scores.
            logger.warning(
                "[RERANK] semantic rerank 실패 — 원본 순서 유지", exc_info=True
            )
            for doc in documents:
                doc.metadata["rerank_score"] = 0.0
                doc.metadata["rerank_engine"] = "semantic"
            # The failure fallback must still honor top_k (round-1
            # interrogate pin): returning every document here inflates
            # the context the caller asked to bound.
            return documents[:top_k], [0.0] * min(top_k, len(documents))

        # Stable descending sort (round-10 pin): argsort()[::-1] reverses
        # ties, evicting head candidates from top_k on equal scores.
        ranked_indices = rank_top_k_indices(similarities, top_k)
        ranked_docs = [documents[i] for i in ranked_indices]
        ranked_scores = [float(similarities[i]) for i in ranked_indices]

        for doc, score in zip(ranked_docs, ranked_scores, strict=False):
            doc.metadata["rerank_score"] = score
            # Tag the producing engine on the document itself (round-6
            # interrogate pin): the module-global active-engine flag races
            # under concurrent sessions and mislabels in-flight scores.
            doc.metadata["rerank_engine"] = "semantic"

        return ranked_docs, ranked_scores

    async def _get_query_embedding(self, query: str) -> np.ndarray:
        """쿼리 임베딩을 생성합니다 (LRU 캐시 활용).

        P1: CacheBackedEmbeddings 패턴 — 문서 캐시와 동일하게 모델 네임스페이스와
        공백 정규화를 키에 포함한다. 기존에는 원문 쿼리만 키라 임베더 교체 시
        차원 불일치 벡터가 재사용될 수 있었다.
        """
        model = _embedder_cache_namespace(self.embedder)
        key = f"{model}:{_text_hash(query)}"
        # Nameless embedders bypass the shared caches entirely
        # (round-4 interrogate pin): the "" namespace would otherwise be
        # shared by every nameless embedder, poisoning cross-embedder reuse.
        if model:
            cached = self._query_emb_cache.get(key)
            if cached is not None:
                self._query_emb_cache.move_to_end(key)
                return cached

        from core.resource_manager import get_resource_manager

        coordinator = get_resource_manager()
        async with coordinator.use_embedder(embedder=self.embedder):
            vec = await asyncio.to_thread(self.embedder.embed_query, query)
        vec_np = _normalize_embedding(vec, 0)
        if vec_np is None:
            raise ValueError("invalid query embedding")
        if model:
            self._query_emb_cache[key] = vec_np
            self._query_emb_cache.move_to_end(key)
            if len(self._query_emb_cache) > _QUERY_EMB_CACHE_MAX:
                self._query_emb_cache.popitem(last=False)
        return vec_np

    async def _get_doc_embeddings(
        self, documents: list[Document], dim: int = 0
    ) -> np.ndarray:
        """문서 임베딩 배치를 생성합니다 (메타데이터 캐시 재사용)."""
        texts: list[str] = []
        text_hashes: list[str] = []
        indices_needing_emb: list[int] = []
        vecs: list[np.ndarray | None] = [None] * len(documents)
        model = _embedder_cache_namespace(self.embedder)

        for i, doc in enumerate(documents):
            content = doc.page_content
            content_hash = _text_hash(content)
            meta_vec = doc.metadata.get("embedding_vector")
            meta_hash = doc.metadata.get("embedding_text_hash", content_hash)

            # 1. Metadata FIRST: 정규화 해시 일치 + dim 일치 + 임베더 신원 일치 시
            # 재사용 (스칼라/비수치 등 정규화 불가 메타데이터는 캐시 미스로 취급해
            # 재계산한다). 신원 없는(무명) 임베더는 메타데이터 벡터도 재사용하지
            # 않는다 — 다른 임베더가 스탬프한 벡터를 빌려오는 교차 오염 방지
            # (round-5 interrogate pin).
            if (
                meta_hash == content_hash
                and model
                and doc.metadata.get("embedding_namespace") == model
            ):
                meta_np = _normalize_embedding(meta_vec, dim)
                if meta_np is not None:
                    vecs[i] = meta_np
                    continue

            # 2. Module-level persistent cache (skipped for nameless
            # embedders — see _get_query_embedding).
            cached_vec = (
                _get_cached_emb(content, model, text_hash=content_hash)
                if model
                else None
            )
            if cached_vec is not None:
                cached_np = _normalize_embedding(cached_vec, dim)
                if cached_np is not None:
                    vecs[i] = cached_np
                    doc.metadata["embedding_vector"] = cached_vec
                    doc.metadata["embedding_text_hash"] = content_hash
                    doc.metadata["embedding_namespace"] = model
                    continue

            # 3. Need to compute
            texts.append(content)
            text_hashes.append(content_hash)
            indices_needing_emb.append(i)

        if texts:
            # [R3b-06] batch_size 단위로 분할해 embed_documents 호출 — 후보 풀 확대 시
            # 단일 대형 배열 요청(Ollama /api/embed 한도) 회귀를 방지한다.
            # Slot-aligned with ``texts``: a failed or short batch leaves its
            # own slots as None (zero fallback below) instead of shifting
            # later batches onto earlier documents and poisoning their cache.
            embedded_raw: list[Any] = [None] * len(texts)
            valid_count = 0
            from core.resource_manager import get_resource_manager

            coordinator = get_resource_manager()
            for start in range(0, len(texts), self.batch_size):
                batch = texts[start : start + self.batch_size]
                async with coordinator.use_embedder(embedder=self.embedder):
                    try:
                        batch_vecs = await asyncio.to_thread(
                            self.embedder.embed_documents, batch
                        )
                    except Exception:
                        logger.warning(
                            "[RERANK] embed_documents 실패 — 영벡터 폴백",
                            exc_info=True,
                        )
                        batch_vecs = None
                if batch_vecs is None:
                    continue
                try:
                    batch_list = list(batch_vecs)
                except TypeError:
                    logger.warning(
                        "[RERANK] embed_documents 반환이 순회 불가 — 영벡터 폴백"
                    )
                    continue
                for offset, vec in enumerate(batch_list[: len(batch)]):
                    embedded_raw[start + offset] = vec
                    valid_count += 1
            normalized = [_normalize_embedding(v, dim) for v in embedded_raw]
            pad_dim = dim
            if pad_dim <= 0:
                pad_dim = next((len(n) for n in normalized if n is not None), 0)
            if valid_count < len(texts) or any(n is None for n in normalized):
                # 부족/무효 벡터는 영벡터 폴백으로 채워 rerank 전체가 죽지 않게 한다.
                logger.warning(
                    "[RERANK] embed_documents 반환 부족/무효 (%d/%d) — 영벡터 폴백",
                    valid_count,
                    len(texts),
                )
            for pos, (idx, c_hash) in enumerate(
                zip(indices_needing_emb, text_hashes, strict=True)
            ):
                vec_np = normalized[pos] if pos < len(normalized) else None
                if vec_np is None:
                    # Invalid/missing vectors are not cached or stamped.
                    vecs[idx] = np.zeros(pad_dim, dtype="float32")
                    continue
                vecs[idx] = vec_np
                vec_list = vec_np.tolist()
                documents[idx].metadata["embedding_vector"] = vec_list
                documents[idx].metadata["embedding_text_hash"] = c_hash
                documents[idx].metadata["embedding_namespace"] = model
                if model:
                    _set_cached_emb(
                        documents[idx].page_content, vec_list, model, text_hash=c_hash
                    )

        # 모든 벡터가 None이 아닌지 확인 (vecs[0]이 None일 수 있어 like 금지)
        fill_dim = dim
        if fill_dim <= 0:
            fill_dim = next((len(v) for v in vecs if v is not None), 0)
        result_vecs = [
            v if v is not None else np.zeros(fill_dim, dtype="float32") for v in vecs
        ]
        return np.stack(result_vecs)

    @staticmethod
    def _cosine_similarity_batch(
        query_vec: np.ndarray, doc_vecs: np.ndarray
    ) -> np.ndarray:
        """벡터화된 코사인 유사도 계산 (공용 구현 위임, R: Group 6)."""
        return cosine_similarity_batch(query_vec, doc_vecs, eps=1e-9)


class AsyncCrossEncoderReranker:
    """FlashRank 크로스-인코더 리랭커 (ONNX, CPU).

    쿼리-문서 쌍을 직접 스코어링해 bi-encoder 임베딩 재정렬보다 정확도가 높습니다.
    FlashRank 로드/추론 중 예외 발생 시 AsyncSemanticReranker로 폴백합니다.
    """

    def __init__(self) -> None:
        self._score_cache: OrderedDict[RerankScoreKey, list[float]] = OrderedDict()

    @staticmethod
    def _score_cache_key(documents: list[Document], query: str) -> RerankScoreKey:
        """정확히 동일한 요청만 히트하도록 키를 구성합니다."""
        return (
            " ".join(query.split()),
            RERANKER_MODEL_NAME,
            tuple(_text_hash(doc.page_content) for doc in documents),
            RERANKER_MAX_LENGTH,
        )

    def clear_score_cache(self) -> None:
        """점수 캐시를 비웁니다 (콜드/웜 벤치마크용 공개 API)."""
        self._score_cache.clear()

    def _cache_scores(
        self,
        key: RerankScoreKey,
        num_docs: int,
        results: list[dict[str, Any]],
    ) -> None:
        """FlashRank 결과를 원본 후보 순서의 점수로 저장합니다 (결과 이상 시 스킵)."""
        if len(results) != num_docs:
            return
        by_id: dict[int, float] = {}
        for passage in results:
            try:
                idx = int(passage["id"])
                score = float(passage["score"])
            except (KeyError, TypeError, ValueError):
                return
            by_id[idx] = score
        if sorted(by_id) != list(range(num_docs)):
            return
        self._score_cache[key] = [by_id[i] for i in range(num_docs)]
        self._score_cache.move_to_end(key)
        if len(self._score_cache) > _SCORE_CACHE_MAX:
            self._score_cache.popitem(last=False)

    @staticmethod
    def _rank_and_tag(
        pairs: list[tuple[Document, float]], top_k: int
    ) -> tuple[list[Document], list[float]]:
        """미스 경로와 동일한 안정 정렬 + rerank_score 메타데이터 부여.

        입력 Document를 변이하지 않는다 — 태그는 복사본에만 쓴다.
        """
        ranked = sorted(pairs, key=lambda item: item[1], reverse=True)[:top_k]
        ranked_docs = [_copy_document(doc) for doc, _ in ranked]
        ranked_scores = [score for _, score in ranked]
        for doc, score in zip(ranked_docs, ranked_scores, strict=False):
            doc.metadata["rerank_score"] = score
            doc.metadata["rerank_engine"] = "flashrank"
        return ranked_docs, ranked_scores

    async def rerank(
        self,
        documents: list[Document],
        query: str,
        top_k: int = 10,
    ) -> tuple[list[Document], list[float]]:
        """FlashRank로 문서들을 재순위화합니다 (실패 시 bi-encoder 폴백).

        실패 분류 (R3b-03):
        - 의존성 부재(ImportError) → semantic 폴백 고정 (error 로그)
        - 로드/추론 실패(회로 차단 ResourceBuildError·네트워크·파일 포함) → semantic 폴백.
          재시도 정책은 resource_manager의 실패 네거티브 캐시(회로 차단기)가 관리한다.
        - 그 외(자체 점수 매핑 버그 등 프로그래밍 오류) → 은닉하지 않고 재발생.
        """
        if not documents:
            return [], []

        _set_active_engine("flashrank")

        key = self._score_cache_key(documents, query)
        cached_scores = self._score_cache.get(key)
        if cached_scores is not None:
            self._score_cache.move_to_end(key)
            pairs = list(zip(documents, cached_scores, strict=True))
            return self._rank_and_tag(pairs, top_k)

        # (1) 의존성 부재 → 영구 폴백
        try:
            from flashrank import RerankRequest

            from core.model_loader import ModelManager
            from core.resource_manager import get_resource_manager

            ranker = await ModelManager.get_flashranker()
            coordinator = get_resource_manager()
            request = RerankRequest(
                query=query,
                passages=[
                    {"id": i, "text": doc.page_content}
                    for i, doc in enumerate(documents)
                ],
            )
            # (2) 로드/추론 실패 → 폴백 (재시도 정책은 회로 차단기가 담당)
            async with coordinator.use_flashranker(ranker=ranker):
                results = await asyncio.to_thread(ranker.rerank, request)
        except (ImportError, ModuleNotFoundError) as e:
            logger.error(
                f"[RERANK] FlashRank 의존성 부재 ({e}) — semantic 폴백 고정",
                exc_info=True,
            )
            return await (await _get_semantic_fallback_reranker()).rerank(
                documents, query, top_k
            )
        except Exception as e:
            logger.warning(
                f"[RERANK] FlashRank 로드/추론 실패 ({type(e).__name__}: {e}) — "
                "semantic 폴백 (재시도는 네거티브 캐시 회로 차단기가 관리)",
                exc_info=True,
            )
            return await (await _get_semantic_fallback_reranker()).rerank(
                documents, query, top_k
            )

        self._cache_scores(key, len(documents), results)

        # (3) 우리 모듈의 점수 매핑/정렬 — 프로그래밍 오류는 은닉하지 않고 재발생.
        try:
            pairs = [(documents[p["id"]], float(p["score"])) for p in results]
            return self._rank_and_tag(pairs, top_k)
        except Exception:
            logger.error(
                "[RERANK] FlashRank 결과 점수 매핑 중 오류 — 폴백하지 않고 재발생",
                exc_info=True,
            )
            raise


# FlashRank 실패 폴백용 semantic 리랭커 싱글턴 — 쿼리마다 새 인스턴스가 생성돼
# _query_emb_cache 웜업 이점이 사라지는 것을 방지한다 (R3b-03).
_semantic_fallback_reranker: AsyncSemanticReranker | None = None


async def _get_semantic_fallback_reranker() -> AsyncSemanticReranker:
    """현재 임베더에 묶인 폴백 싱글턴을 반환한다.

    임베더 정체성(``is``)으로 키잉한다 — 임베딩 모델을 바꾸면 폴백도
    새 임베더로 재생성된다 (첫 임베더를 영원히 붙잡지 않음). 초기화는
    ``get_async_reranker``와 같은 루프별 double-checked lock으로 직렬화한다.
    """
    global _semantic_fallback_reranker
    from core.model_loader import ModelManager

    embedder = await ModelManager.get_embedder()
    current = _semantic_fallback_reranker
    if current is not None and current.embedder is embedder:
        return current
    async with _get_reranker_init_lock():
        # 락 대기 중 다른 코루틴이 재생성했을 수 있으므로 최신 임베더로 재검사.
        embedder = await ModelManager.get_embedder()
        current = _semantic_fallback_reranker
        if current is not None and current.embedder is embedder:
            return current
        _semantic_fallback_reranker = AsyncSemanticReranker(embedder)
        return _semantic_fallback_reranker


# 전역 인스턴스 (지연 초기화)
_async_reranker: AsyncSemanticReranker | AsyncCrossEncoderReranker | None = None

# get_async_reranker 초기화 잠금 — 이벤트 루프 변경(테스트 등) 시 재생성한다 (R3b-04).
_reranker_init_lock: asyncio.Lock | None = None
_reranker_init_lock_loop: asyncio.AbstractEventLoop | None = None


def _get_reranker_init_lock() -> asyncio.Lock:
    global _reranker_init_lock, _reranker_init_lock_loop
    loop = asyncio.get_running_loop()
    if _reranker_init_lock is None or _reranker_init_lock_loop is not loop:
        _reranker_init_lock = asyncio.Lock()
        _reranker_init_lock_loop = loop
    return _reranker_init_lock


async def _reranker_matches_current_inputs(
    current: AsyncSemanticReranker | AsyncCrossEncoderReranker | None,
) -> bool:
    """싱글턴이 현재 엔진 설정 + 임베더에 여전히 묶여 있는지 판정한다.

    semantic 경로는 임베더 정체성(``is``)까지 확인한다 — 모델을 바꾸면
    옛 임베딩 공간의 싱글턴을 계속 쓰지 않도록 재생성을 유발한다
    (폴백 싱글턴 ``_get_semantic_fallback_reranker``와 동일 계약).
    """
    if current is None:
        return False
    if RERANKER_ENGINE == "semantic":
        if not isinstance(current, AsyncSemanticReranker):
            return False
        from core.model_loader import ModelManager

        return current.embedder is await ModelManager.get_embedder()
    return isinstance(current, AsyncCrossEncoderReranker)


async def get_async_reranker() -> AsyncSemanticReranker | AsyncCrossEncoderReranker:
    """RERANKER_ENGINE 설정에 따라 전역 리랭커 인스턴스를 반환합니다.

    - "semantic": bi-encoder (AsyncSemanticReranker, 기존 동작)
    - "auto"/"flashrank": FlashRank 크로스-인코더 (실패 시 semantic 폴백)

    await 지점에서의 태스크 전환에도 단일 인스턴스를 보장하기 위해
    double-checked locking(asyncio.Lock)으로 초기화를 직렬화한다 (R3b-04).
    반환 전 현재 엔진 설정/임베더와 대조해 어긋난 싱글턴은 재생성한다.
    """
    global _async_reranker
    if not await _reranker_matches_current_inputs(_async_reranker):
        async with _get_reranker_init_lock():
            if not await _reranker_matches_current_inputs(_async_reranker):
                if RERANKER_ENGINE == "semantic":
                    from core.model_loader import ModelManager

                    embedder = await ModelManager.get_embedder()
                    _async_reranker = AsyncSemanticReranker(embedder)
                    _set_active_engine("semantic")
                    engine = "semantic"
                else:
                    _async_reranker = AsyncCrossEncoderReranker()
                    _set_active_engine("flashrank")
                    engine = "flashrank"
                logger.info(f"[RERANK] engine={engine}")
    assert _async_reranker is not None
    return _async_reranker
