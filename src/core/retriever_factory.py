"""
벡터 저장소 및 리트리버 컴포넌트 생성을 담당하는 팩토리 모듈.
"""

import asyncio
import logging
from typing import Any

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from common.config import RETRIEVER_BM25_BACKEND, RETRIEVER_CONFIG
from common.exceptions import VectorStoreError
from common.ranking import top_k_indices as rank_top_k_indices
from common.text_utils import bm25_tokenizer, has_bm25_tokens
from core.session import SessionManager

logger = logging.getLogger(__name__)

FAISS_LEAN_METADATA_KEYS: frozenset[str] = frozenset(
    {"page", "current_section", "section_path", "rerank_score", "score", "doc_id"}
)

FAISS_COORD_KEYS: frozenset[str] = frozenset({"word_coords", "page_coords", "coords"})


def strip_coord_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    """좌표 블롭 키를 제거한 메타데이터 복사본을 반환합니다 (원본 불변)."""
    return {k: v for k, v in metadata.items() if k not in FAISS_COORD_KEYS}


def to_lean_documents(documents: list[Any] | None) -> list[Any]:
    """문서 목록(Document 객체 또는 dict)의 메타데이터에서 좌표 블롭을 일괄 제거한 린 복사본을 반환합니다."""
    if not documents:
        return []
    lean_docs: list[Any] = []
    for d in documents:
        if hasattr(d, "metadata") and isinstance(d.metadata, dict):
            lean_docs.append(
                type(d)(
                    page_content=d.page_content,
                    metadata=strip_coord_metadata(d.metadata),
                )
            )
        elif (
            isinstance(d, dict) and "metadata" in d and isinstance(d["metadata"], dict)
        ):
            lean_docs.append({**d, "metadata": strip_coord_metadata(d["metadata"])})
        else:
            lean_docs.append(d)
    return lean_docs


def is_faiss_lean(metadata: dict[str, Any]) -> bool:
    """메타데이터 키가 린 허용 집합의 부분집합인지 판정합니다."""
    return set(metadata.keys()) <= FAISS_LEAN_METADATA_KEYS


def _faiss_gpu_supported(faiss_mod: Any) -> bool:
    """faiss-gpu 설치 여부를 심볼 존재로 판정합니다 (GPU 자동 감지 fail-safe).

    R3a-05: faiss-cpu에는 GPU 심볼(``StandardGpuResources``,
    ``index_cpu_to_gpu_multiple``, ``GpuMultipleClonerOptions``)이 없어
    ``faiss.get_num_gpus()``만으로는 GPU 사용을 판정할 수 없다. faiss-gpu가
    설치된 경우에만 GPU 경로를 활성화한다 (실측: faiss-cpu 1.9.0에서 세 심볼 부재).
    """
    return all(
        hasattr(faiss_mod, name)
        for name in (
            "StandardGpuResources",
            "index_cpu_to_gpu_multiple",
            "GpuMultipleClonerOptions",
            "get_num_gpus",
        )
    )


def _configure_hnsw_efsearch(index: Any, index_type: str, ef_search: int) -> None:
    """HNSW 인덱스의 efSearch를 설정합니다 (GPU 사용 여부와 무관).

    FAISS 가이드: HNSW의 speed-accuracy 트레이드오프는 ``efSearch``로 조절한다.
    R3a-05: GPU가 활성 감지돼도 HNSW 티어는 GPU 전환 대상이 아니므로("Supported
    on GPU: no") CPU HNSW 인덱스에 항상 의도한 efSearch를 적용해야 한다.
    """
    import faiss

    if "HNSW" not in index_type:
        return
    try:
        hnsw_index = faiss.downcast_index(index)
        hnsw_index.hnsw.efSearch = ef_search
        logger.debug(f"[FAISS] HNSW efSearch 설정: {ef_search}")
    except Exception as e:
        logger.warning(f"[FAISS] HNSW efSearch 설정 실패 (무시): {e}")


def create_vector_store(
    docs: list[Document],
    embedder: Embeddings,
    vectors: Any = None,
    session_id: str | None = None,
) -> Any:
    """FAISS 벡터 저장소를 생성합니다."""
    import uuid

    import faiss
    import numpy as np
    import torch
    from langchain_community.docstore.in_memory import InMemoryDocstore
    from langchain_community.vectorstores import FAISS
    from langchain_community.vectorstores.utils import DistanceStrategy

    if vectors is None:
        raise VectorStoreError(
            details={
                "reason": "vectors required; callers must pass precomputed embeddings"
            }
        )
    else:
        if isinstance(vectors, list):
            vectors = np.vstack(vectors)
            # 메모리 효율: 타입 변환만 수행하고 복사 최소화
            if vectors.dtype != np.float32:
                vectors = vectors.astype("float32", copy=False)
        else:
            vectors = np.ascontiguousarray(vectors, dtype="float32")
        if vectors.ndim != 2 or vectors.shape[0] != len(docs):
            raise VectorStoreError(
                details={
                    "reason": "vector count must match document count",
                    "vectors": vectors.shape,
                    "documents": len(docs),
                }
            )
        logger.info(f"[FAISS] Using pre-computed vectors: {vectors.shape}")

    # GPU 자동 감지 및 설정 — faiss-gpu 심볼 존재 시에만 활성화 (R3a-05)
    use_gpu = False
    gpu_device = 0
    try:
        if _faiss_gpu_supported(faiss) and torch.cuda.is_available():
            ngpus = faiss.get_num_gpus()
            if ngpus > 0:
                use_gpu = True
                gpu_device = torch.cuda.current_device()
                logger.info(
                    f"[FAISS GPU] 활성화 (Device: {gpu_device}, Count: {ngpus})"
                )
    except Exception as e:
        logger.warning(f"[FAISS GPU] 자동 감지 실패: {e}. CPU 모드로 진행합니다.")
        use_gpu = False

    from common.config import VECTOR_STORE_CONFIG

    index_params = VECTOR_STORE_CONFIG.get("index_params", {})
    use_l2 = index_params.get("use_l2_norm", True)
    hnsw_m = index_params.get("hnsw_m", 32)
    # [수정] config.yml에서 임계값 로드 (기본값 5000)
    q_threshold = index_params.get("quantization_threshold", 5000)
    # [R3a-02] config.yml에서 IVF nprobe 로드 (기본값 16)
    nprobe_config = int(index_params.get("nprobe", 16))

    # GPU 인덱스 및 정규화 전략 최적화
    # [최적화] 조건부 L2 정규화 — 이미 정규화된 벡터는 건너뜀
    index_vectors = vectors
    if use_l2:
        norms = np.linalg.norm(vectors, axis=1)
        if np.any(np.abs(norms - 1.0) > 1e-3):
            # ascontiguousarray는 이미 float32 연속 배열을 그대로 반환하므로,
            # 호출자가 캐시한 임베딩을 변형하지 않도록 사본을 정규화한다.
            index_vectors = vectors.copy()
            faiss.normalize_L2(index_vectors)
            logger.debug("[FAISS] L2 정규화 수행 완료")
        else:
            logger.debug("[FAISS] 벡터가 이미 정규화됨 — 건너뜀")

    # [최적화] 문서 규모 및 벤치마크 결과에 따른 적응형 인덱스 전략 (Adaptive Strategy)
    chunk_count = len(docs)
    d = vectors.shape[1]
    # nlist는 IVF 티어에서만 사용 (타 티어에서 mypy unbound 방지용 초기값)
    nlist = 0

    if chunk_count < 500:
        # 1단계: 초소형 (정밀도 100%, 전수 조사 오버헤드 없음)
        index_type = "Flat"
        ef_search = 0
    elif chunk_count < q_threshold:
        # 2단계: 중소형 (그래프 기반 고속 검색, 정밀도 우선)
        index_type = f"HNSW{hnsw_m},Flat"
        ef_search = 64
    elif chunk_count < 20000:
        # 3단계: 대형 (양자화 임계값 적용, 메모리 75% 절감)
        index_type = f"HNSW{hnsw_m},SQ8"
        ef_search = 256
    else:
        # 4단계: 초대형 (클러스터링 기반 검색 범위 축소 + 양자화)
        nlist = int(4 * np.sqrt(chunk_count))
        index_type = f"IVF{nlist},SQ8"
        ef_search = 0  # IVF는 nprobe 사용

    logger.info(f"[FAISS] 적응형 전략 적용: {index_type} (Chunks: {chunk_count})")
    SessionManager.add_status_log(
        f"최적 인덱스 구축 중 ({index_type})", session_id=session_id
    )

    # 인덱스 생성 (코사인 유사도 기준 INNER_PRODUCT 사용)
    index = faiss.index_factory(d, index_type, faiss.METRIC_INNER_PRODUCT)

    # [수정] IVF/SQ 기법은 데이터 분포 학습(Train)이 필수이므로 조건부로 호출
    # [일관성] 중복 호출을 피하고 한 번만 확실하게 훈련
    # Train on the same (normalized) vectors that get added below
    # (round-3 interrogate pin): training SQ8 on raw vectors while adding
    # normalized ones fit the codebook to the wrong scale and silently
    # killed recall for small-norm clusters.
    if any(x in index_type for x in ["IVF", "SQ"]):
        logger.info(f"[FAISS] 인덱스 분포 학습 중... ({index_type})")
        index.train(index_vectors)

    # [R3a-02] IVF 검색 파라미터 nprobe 설정 — FAISS 기본값 1은 전체 nlist 중
    # 단 1개 셀만 탐색해 리콜 붕괴. nprobe=min(config, nlist) 상한으로 가드.
    if index_type.startswith("IVF"):
        nprobe = max(1, min(nprobe_config, nlist))
        index.nprobe = nprobe
        logger.info(f"[FAISS] IVF nprobe 설정: {nprobe} (nlist: {nlist})")

    # GPU 인덱스로 전환 — faiss-gpu + NVIDIA GPU + 초대형(IVF) 티어에서만 활성화.
    # 근거 (R3a-05): FAISS 가이드 — HNSW는 "Supported on GPU: no". HNSW 티어
    # (5000~20000 청크)를 GPU로 복제하면 예외 → 불필요한 CPU 폴백만 유발하므로
    # 2만 이상 IVF 티어만 전환한다. nprobe는 위에서 CPU 인덱스에 먼저 설정돼
    # 복제 시에도 보존된다.
    if use_gpu and chunk_count >= 20000 and index_type.startswith("IVF"):
        try:
            from core.model_loader import ModelManager

            gpu_res = ModelManager.get_faiss_gpu_resources()
            if gpu_res:
                co = faiss.GpuMultipleClonerOptions()
                co.shard = True
                co.usePrecomputed = False

                gpu_index = faiss.index_cpu_to_gpu_multiple(gpu_res, index, co)
                logger.info(
                    "[FAISS GPU] CPU 인덱스를 GPU로 복사 완료 (Singleton Resources)"
                )
                index = gpu_index
            else:
                use_gpu = False
        except Exception as e:
            logger.warning(f"[FAISS GPU] 전환 실패, CPU 사용: {e}")
            use_gpu = False

    index.add(index_vectors)

    # efSearch 설정 — use_gpu와 무관하게 HNSW 인덱스에 적용 (R3a-05)
    _configure_hnsw_efsearch(index, index_type, ef_search)

    doc_ids = [str(uuid.uuid4()) for _ in range(chunk_count)]
    # zero-coords invariant: 좌표 블롭은 SQLite 사이드캐시에만 두고 FAISS
    # docstore에는 절대 저장하지 않습니다. 라우팅 키(file_hash/file_path/page/
    # bbox/has_coordinates)는 하이드레이터가 소비하므로 보존합니다.
    new_docs = {
        doc_id: Document(
            page_content=doc.page_content,
            metadata=strip_coord_metadata(doc.metadata),
        )
        for doc_id, doc in zip(doc_ids, docs, strict=False)
    }
    docstore = InMemoryDocstore(new_docs)
    index_to_docstore_id = dict(enumerate(doc_ids))

    return FAISS(
        embedding_function=embedder,
        index=index,
        docstore=docstore,
        index_to_docstore_id=index_to_docstore_id,
        distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT,
    )


def create_bm25_retriever(docs: list[Document], backend: str | None = None) -> Any:
    """BM25 리트리버를 생성합니다.

    코퍼스의 모든 문서가 ``bm25_tokenizer`` 로 빈 토큰 목록을 만들면
    ``rank_bm25._calc_idf`` 가 0으로 나눗셈(``ZeroDivisionError``)을 일으키므로,
    이 경우 ``None`` 을 반환해 호출부가 벡터 전용 검색으로 폴백하게 합니다.
    (하류의 ``graph_builder`` 는 ``bm25`` 가 falsy면 BM25 검색을 건너뜁니다.)

    ``backend``: "rank-bm25" (기본) | "bm25s" (opt-in). None이면
    ``RETRIEVER_BM25_BACKEND`` config를 따른다. bm25s 미설치/실패 시
    rank-bm25로 폴백한다 (점진적 래핑).
    """
    from langchain_community.retrievers import BM25Retriever

    if not has_bm25_tokens([doc.page_content for doc in docs]):
        logger.warning(
            "[BM25] 코퍼스에 유효 토큰이 없어 BM25 생성을 건너뜁니다 (vector-only 폴백)."
        )
        return None

    selected = (backend or RETRIEVER_BM25_BACKEND or "rank-bm25").lower()
    k = RETRIEVER_CONFIG["search_kwargs"]["k"]
    if selected == "bm25s":
        try:
            from core.bm25_backends import build_bm25s_retriever

            retriever = build_bm25s_retriever(docs, k)
            logger.info("[BM25] bm25s 백엔드 사용")
            return retriever
        except ImportError as e:
            logger.warning(f"[BM25] bm25s 미설치로 rank-bm25 폴백: {e}")
        except Exception as e:
            logger.warning(f"[BM25] bm25s 구축 실패로 rank-bm25 폴백: {e}")

    retriever = BM25Retriever.from_documents(docs, preprocess_func=bm25_tokenizer)
    retriever.k = k
    return retriever


def _bm25_results_with_scores(retriever: Any, query: str, k: int) -> list[Document]:
    """rank_bm25 점수를 ``metadata["score"]``에 주입한 BM25 상위 결과를 반환합니다."""
    import numpy as np

    tokenized_query = retriever.preprocess_func(query)
    # 1) 전체 문서 대상 BM25 점수 1회만 계산
    scores = np.asarray(retriever.vectorizer.get_scores(tokenized_query))

    # 2) 상위 k개 문서의 인덱스 추출 (내림차순, 동점 시 코퍼스 순서 유지)
    top_k_indices = rank_top_k_indices(scores, k)

    # 3) O(k)로 직접 문서와 점수 주입 (중간 딕셔너리 할당 제거)
    # D2: 풀 공유 Document를 직접 변이하지 않는다. retriever.docs[idx]는
    # 리소스 풀의 공용 객체이므로 metadata에 점수를 쓰면 다음 쿼리·다른 세션까지
    # 오염된다. 점수를 주입한 복사본을 반환한다.
    results = []
    for idx in top_k_indices:
        src = retriever.docs[idx]
        results.append(
            Document(
                page_content=src.page_content,
                metadata={**src.metadata, "score": float(scores[idx])},
            )
        )
    return results


async def search_bm25_with_scores(retriever: Any, query: str, k: int) -> list[Document]:
    """BM25 검색 결과를 실제 rank_bm25 점수와 함께 반환합니다.

    실제 ``BM25Retriever``/``Bm25sAdapter``면 동기 내부 호출을 스레드로
    실행해 점수를 주입하고, 그 외 객체(테스트 대역 등)는 ``ainvoke`` 폴백.
    (duck-typing: ``vectorizer.get_scores`` + ``docs`` + ``preprocess_func``)
    """
    from unittest.mock import AsyncMock, Mock

    from langchain_community.retrievers import BM25Retriever

    if hasattr(retriever, "retrieve_with_scores") and not isinstance(
        retriever, (Mock, AsyncMock)
    ):
        return await asyncio.to_thread(retriever.retrieve_with_scores, query, k)

    # Duck-typing guard must reject AsyncMock/test doubles: they auto-create
    # any attribute, so require concrete shapes (docs is a real list and
    # vectorizer.get_scores is a non-Mock callable).
    vectorizer = getattr(retriever, "vectorizer", None)
    docs_attr = getattr(retriever, "docs", None)
    preprocess = getattr(retriever, "preprocess_func", None)
    get_scores = getattr(vectorizer, "get_scores", None) if vectorizer else None
    is_scored_retriever = isinstance(retriever, BM25Retriever) or (
        isinstance(docs_attr, list)
        and callable(preprocess)
        and not isinstance(preprocess, Mock)
        and vectorizer is not None
        and callable(get_scores)
        and not isinstance(get_scores, Mock)
    )
    if is_scored_retriever:
        return await asyncio.to_thread(_bm25_results_with_scores, retriever, query, k)
    docs = await retriever.ainvoke(query)
    return list(docs)


def embed_faiss_query_vector(retriever: Any, query: str) -> Any | None:
    """FAISS 쿼리 벡터를 미리 임베딩해 반환합니다 (embed_ms 분리 계측용).

    ``VectorStoreRetriever``가 아니면 ``None``을 반환해 호출자가 기존 경로로
    폴백하게 한다. 반환 벡터는 L2 정규화된 1-D ``float32`` 배열이다.
    """
    from langchain_core.vectorstores import VectorStoreRetriever

    if not isinstance(retriever, VectorStoreRetriever):
        return None
    import faiss
    import numpy as np

    vector_store = retriever.vectorstore
    embed_fn = vector_store.embedding_function
    query_vec = (
        embed_fn.embed_query(query)
        if hasattr(embed_fn, "embed_query")
        else embed_fn(query)
    )
    query_np = np.asarray(query_vec, dtype="float32").reshape(1, -1)
    faiss.normalize_L2(query_np)
    return query_np[0]


def _faiss_results_with_scores(
    retriever: Any, query: str, k: int, query_vector: Any | None = None
) -> list[Document]:
    """FAISS ``similarity_search_with_score``의 유사도 점수를 metadata에 주입합니다.

    프로젝트 인덱스는 ``MAX_INNER_PRODUCT``(L2 정규화 벡터)이므로 점수가 클수록
    유사하며 ``index.search``가 내림차순으로 반환한다.

    ``query_vector``가 주어지면 임베딩 라운드트립을 건너뛰고 FAISS 연산만 수행해
    ``embed_ms``/``faiss_ms`` 분리가 가능하다. 구간 정의는
    ``retrieve_and_rerank``의 [TIMING] 로그 단일 주석을 정본으로 한다.
    """
    import faiss
    import numpy as np

    vector_store = retriever.vectorstore
    if query_vector is None:
        # [R3a-07] 쿼리 벡터 L2 정규화 — 인덱스 벡터는 구축 시 정규화되었으므로
        # 쿼리도 동일 규격으로 맞춰 IP(내적)를 진짜 코사인 유사도로 고정한다.
        # Ollama 임베더는 단위벡터를 반환하나 HF/기타 백엔드는 미보장 — 명시적
        # 정규화로 계약을 코드에 고정해 임베더 교체 시 회귀를 방지한다.
        embed_fn = vector_store.embedding_function
        query_vec = (
            embed_fn.embed_query(query)
            if hasattr(embed_fn, "embed_query")
            else embed_fn(query)
        )
        query_np = np.asarray(query_vec, dtype="float32").reshape(1, -1)
        faiss.normalize_L2(query_np)
        query_vector = query_np[0]

    docs_scores = vector_store.similarity_search_with_score_by_vector(query_vector, k=k)
    # D2: FAISS docstore가 반환한 Document도 풀 공유 객체일 수 있으므로
    # 원본 변이 없이 점수 주입 복사본을 반환한다.
    return [
        Document(
            page_content=doc.page_content,
            metadata={**doc.metadata, "score": float(score)},
        )
        for doc, score in docs_scores
    ]


async def search_faiss_with_scores(
    retriever: Any, query: str, k: int, query_vector: Any | None = None
) -> list[Document]:
    """FAISS 검색 결과를 실제 유사도 점수와 함께 반환합니다.

    ``VectorStoreRetriever`` 안의 FAISS vectorstore를 언랩해 점수 포함 경로
    (``similarity_search_with_score``)를 사용하고, 그 외 객체는 ``ainvoke`` 폴백.
    ``query_vector``가 주어지면 임베딩을 건너뛰고 FAISS 연산만 수행한다.
    """
    from langchain_core.vectorstores import VectorStoreRetriever

    if isinstance(retriever, VectorStoreRetriever):
        vector_store = retriever.vectorstore
        from unittest.mock import AsyncMock, Mock

        if hasattr(vector_store, "similarity_search_with_score") and not isinstance(
            vector_store, (Mock, AsyncMock)
        ):
            return await asyncio.to_thread(
                _faiss_results_with_scores, retriever, query, k, query_vector
            )
    docs = await retriever.ainvoke(query)
    return list(docs)
