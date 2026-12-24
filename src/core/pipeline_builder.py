"""
RAG 파이프라인 구축·캐싱·쿼리 설정 로직.
RAGSystem에서 파이프라인 구축 및 실행 설정 책임을 분리하여 캡슐화합니다.
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import logging
import time
import uuid
from collections.abc import Callable
from typing import Any, NamedTuple

from langchain_core.embeddings import Embeddings

from cache.vector_cache import VectorStoreCache
from common.config import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_OLLAMA_MODEL,
    ENABLE_VECTOR_CACHE,
    RERANKER_MODEL_NAME,
    RETRIEVER_CONFIG,
    is_test_env,
)
from common.constants import GRADE_MEMO_KEY
from common.exceptions import EmptyPDFError, InsufficientChunksError, VectorStoreError
from common.identity import stable_instance_identity
from core.build_state import PHASE_DETAIL_KEY, BuildEvent, BuildPhase
from core.chunking import split_documents, warm_embedding_tokenizer_async
from core.document_processor import compute_file_hash, emit_progress, load_pdf_docs
from core.graph._graph_core import _reset_stage_timings
from core.graph.graph_builder import build_graph, invalidate_graph_cache
from core.model_identity import model_identity
from core.resource_manager import get_resource_manager
from core.retriever_factory import create_bm25_retriever, create_vector_store
from core.session import SessionManager
from services.optimization.caching_optimizer import get_cache_manager

logger = logging.getLogger(__name__)

# Last successfully committed file identity for a session. A speculative hash
# published at build entry is never written here, so a failed overlapping build
# rolls back to the real baseline instead of another build's in-flight hash.
_COMMITTED_FILE_KEY = "pipeline_committed_file"

# Per-invocation ownership token for build(). The newest build() call owns
# the session publish; older overlapping builds must neither roll back nor
# commit over it. The committed-marker guard alone cannot tell siblings
# apart before either of them commits.
_BUILD_OWNER_KEY = "_pipeline_build_owner"


class _CommittedFile(NamedTuple):
    file_hash: str | None
    pdf_file_path: str | None
    file_name: str | None


def _embedder_identity(embedder: Any) -> str:
    """Embedder 신원 문자열 — 리트리버 풀 키의 임베더 구분자.

    prepare(조회)와 build(등록)가 반드시 같은 규칙으로 계산해야 같은 풀 키에
    만나므로 한 곳에서만 파생한다. 이름이 없는 임베더는 인스턴스별 고유
    키를 쓴다 (round-9 interrogate pin): 공유 ``unknown`` 버킷은 서로 다른
    무명 임베더의 리트리버를 같은 풀 항목으로 취급하게 했다. 동일 임베더
    객체(세션 캐시)는 동일 신원으로 안정적이다.
    """
    return model_identity(embedder) or stable_instance_identity(embedder)


def _warmup_faiss_import() -> None:
    """FAISS/torch 첫회 import 비용을 선행 로드한다 (P3 cold 5s 회피).

    예외는 무시한다 — 실제 생성 시점에 정상 경로로 재시도된다.
    """
    try:
        import faiss  # noqa: F401
    except Exception as e:
        logger.debug(f"[RAG] [INDEX] FAISS 프리로드 스킵: {e}")
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.get_device_properties(0)
    except Exception as e:
        logger.debug(f"[RAG] [INDEX] torch 프리로드 스킵: {e}")


async def _warmup_flashranker_for_build() -> None:
    """빌드가 끝나기 전에 FlashRank ONNX 세션을 실질 스코어링으로 확정한다.

    빌드 후 프리로드(_schedule_model_preload)는 비차단 백그라운드 태스크이고
    사용자 쿼리가 시작되면 FlashRank 단계를 양보한다. 그래서 빌드 직후 첫
    쿼리의 검색 노드가 FlashRank 콜드 로드(~1.8s)를 직접 지불했다. 빌드
    시작과 동시에 워밍을 띄워 빌드가 끝날 때까지 완료를 기다리면 첫 쿼리는
    항상 워밍된 랭커를 만난다. 실패는 격리해 빌드를 막지 않는다.
    """
    try:
        from core.model_loader import ModelManager, warmup_flashranker

        coordinator = get_resource_manager()
        ranker = await ModelManager.get_flashranker()
        async with coordinator.use_flashranker(ranker=ranker):
            await warmup_flashranker(ranker)
        logger.info("[RAG] [INDEX] FlashRank 워밍 완료")
    except Exception as e:
        logger.warning(
            f"[RAG] [INDEX] FlashRank 워밍 실패 ({type(e).__name__}: {e}) — "
            "빌드 계속 진행",
            exc_info=True,
        )


# --- 모델 프리로드 (1회성, 비차단) ---
# _register_and_finalize 완료 시 기본 Ollama 모델을 백그라운드로 로드하여
# 첫 쿼리 시 LLM 콜드 스타트 지연을 완화합니다. 단일 인스턴스 스케줄링 상태는
# 테스트가 직접 리셋할 수 있도록 모듈 스칼라로 노출합니다.
_preload_lock: asyncio.Lock | None = None
_preload_loop: asyncio.AbstractEventLoop | None = None
_preload_scheduled: bool = False
_preload_task: asyncio.Task[None] | None = None
# 스케줄된(또는 완료된) 프리로드의 대상 모델. 세션 선택 모델이 다르면
# 재스케줄링해야 한다 — 프로세스당 1회 하드 가드는 비기본 모델 세션의
# 첫 쿼리가 항상 콜드 스타트를 지불하게 한다.
_preload_target_model: str | None = None
# 사용자 작업 중 프리로드 단계 진입 시 idle 대기 간격/전체 데드라인(초).
_PRELOAD_IDLE_POLL_S = 0.5
_PRELOAD_IDLE_WAIT_DEADLINE_S = 120.0


async def _preload_model(model_name: str | None = None) -> None:
    """임베딩·FlashRank·LLM을 프리로드합니다. 실패해도 앱을 중단하지 않으며 태스크 예외를 누출하지 않습니다.

    ``model_name``은 LLM 프리로드 단계의 대상 모델(세션 선택 모델)이며,
    생략 시 ``DEFAULT_OLLAMA_MODEL``입니다. 임베딩·FlashRank 단계는 세션과
    무관하므로 기존대로 동작합니다.
    """
    target_model = model_name or DEFAULT_OLLAMA_MODEL
    try:
        from core.model_loader import (
            ModelManager,
            bind_warmup_llm,
            warmup_flashranker,
        )

        coordinator = get_resource_manager()

        def _user_busy() -> bool:
            return SessionManager.any_session_flag(
                "is_generating_answer", "is_building_rag"
            )

        async def _wait_until_idle(stage: str) -> bool:
            """사용자 작업이 끝날 때까지 유계 대기 후 해당 단계부터 재개한다.

            대기 중에는 어떤 락/컨텍스트매니저도 잡지 않으며 전체 데드라인을
            초과해 연장되지 않는다. 테스트 환경에서는 즉시 포기한다(기존
            yield 동작 유지). 데드라인 만료 시 False를 반환한다.
            """
            if not _user_busy():
                return True
            logger.info(
                "[RAG] [PRELOAD] 사용자 작업 우선 — %s 단계 전 프리로드 대기", stage
            )
            if is_test_env():
                return False
            loop = asyncio.get_running_loop()
            deadline = loop.time() + _PRELOAD_IDLE_WAIT_DEADLINE_S
            while _user_busy():
                if loop.time() >= deadline:
                    logger.info(
                        "[RAG] [PRELOAD] %s 단계 대기 데드라인 만료 — 프리로드 포기",
                        stage,
                    )
                    return False
                await asyncio.sleep(_PRELOAD_IDLE_POLL_S)
            return True

        def _abandon_preload() -> None:
            """데드라인 만료로 포기할 때 다음 스케줄링에서 재시도하게 한다."""
            global _preload_scheduled, _preload_target_model
            _preload_scheduled = False
            _preload_target_model = None

        if not await _wait_until_idle("임베딩"):
            _abandon_preload()
            return

        # 1) 임베더 워밍 — 첫 쿼리 시 임베딩 모델 콜드 스타트(~10s) 방지.
        # embed_query는 블로킹 HTTP 호출이므로 to_thread로 실행해 이벤트 루프를 막지 않습니다.
        # 사용 기간 동안 use_embedder CM 으로 pin 하여 퇴출에 의한 use-after-free 방지.
        async with coordinator.use_embedder(model_name=DEFAULT_EMBEDDING_MODEL):
            embedder = await ModelManager.get_embedder(DEFAULT_EMBEDDING_MODEL)
            await asyncio.to_thread(embedder.embed_query, "warmup")
        logger.info("[RAG] [PRELOAD] 임베딩 워밍 완료")

        if not await _wait_until_idle("FlashRank"):
            _abandon_preload()
            return

        # 2) FlashRank 워밍 — 첫 쿼리 시 리랭커 lazy 로드(~10s) 방지.
        # acquire만으로는 ONNX InferenceSession이 뜨지 않으므로 실제 스코어링 1회가
        # 필요하다(측정: 첫 쿼리 rerank_ms=4744.8 → 이후 87.2).
        # FlashRank 실패(의존성 부재 포함)는 LLM 워밍까지 막지 않도록 여기서 격리한다.
        try:
            async with coordinator.use_flashranker(model_name=RERANKER_MODEL_NAME):
                ranker = await ModelManager.get_flashranker()
                await warmup_flashranker(ranker)
            logger.info("[RAG] [PRELOAD] FlashRank 워밍 완료")
        except Exception as e:
            logger.warning(
                f"[RAG] [PRELOAD] FlashRank 워밍 실패 ({type(e).__name__}: {e}) — "
                "LLM 워밍은 계속 진행",
                exc_info=True,
            )

        if not await _wait_until_idle("LLM"):
            _abandon_preload()
            return

        # 3) LLM 프리로드 — 클라이언트 생성만으로는 Ollama 콜드 모델 로드가 첫 쿼리
        # 시점까지 지연되므로, 실질 워밍 추론을 1회 실행해 콜드 스타트를 선행합니다.
        # num_predict=1로 제한해 워밍이 실제 답변 생성을 점유하지 않게 합니다.
        # bind_warmup_llm은 실제 생성과 같은 num_ctx를 포함해야 합니다. 옵션이
        # 다르면 Ollama가 첫 질의에서 모델을 재로드해 TTFT가 다시 ~10s 늘어납니다.
        # invoke는 블로킹 HTTP 호출이므로 to_thread로 실행해 이벤트 루프를 막지 않습니다.
        async with coordinator.use_llm(model_name=target_model):
            llm = await ModelManager.get_llm(target_model)
            warm_llm = bind_warmup_llm(llm)
            # Serialize warmup against user inference on the same semaphore.
            # Without it, warmup and the first real query pile into one Ollama
            # slot while the model is still cold loading; warmup can burn
            # OLLAMA_TIMEOUT and first-answer TTFT balloons
            # (max_concurrent_inference=1).
            async with ModelManager.inference_session():
                await asyncio.to_thread(warm_llm.invoke, "warmup")
        logger.info("[RAG] [PRELOAD] LLM 워밍 추론 완료")
        logger.info(f"[RAG] [PRELOAD] 모델 프리로드 완료: {target_model}")
    except Exception:
        logger.warning(
            f"[RAG] [PRELOAD] 모델 프리로드 실패: {target_model}",
            exc_info=True,
        )


async def _schedule_model_preload(model_name: str | None = None) -> None:
    """모델 프리로드 태스크를 대상 모델당 1회 스케줄링합니다. (이벤트 루프 변경 시 락 재생성)

    ``model_name``은 프리로드할 LLM(세션 선택 모델)이며 생략 시 기본 모델입니다.
    가드가 대상 모델 키잉이 아닌 프로세스/루프당 1회면 비기본 모델 세션이
    영원히 프리로드되지 못합니다.
    """
    # 테스트 환경(CI/유닛)에서는 pytest-asyncio가 테스트마다 이벤트 루프를 교체하므로
    # 프리로드 태스크가 루프 닫힘 시 모델별 Lock을 잡은 채 좌초되어 후속 테스트가
    # Lock.acquire에서 영원히 대기하는 데드락을 유발합니다.
    global _preload_lock, _preload_loop, _preload_scheduled
    global _preload_target_model, _preload_task
    target_model = model_name or DEFAULT_OLLAMA_MODEL
    if is_test_env():
        logger.info("[RAG] [PRELOAD] 테스트 환경 — 프리로드 스킵")
        return
    current_loop = asyncio.get_running_loop()
    scheduled_loop = _preload_loop
    # T1 unified rule (strategy A, best-effort variant): recreate on loop
    # change ONLY when idle. A foreign loop arriving while preload holds the
    # lock skips instead of forking (double warmup) or joining a foreign-bound
    # lock (RuntimeError on first contention) — preload is pure optimization.
    if _preload_lock is not None:
        if _preload_lock.locked() and _preload_loop is not current_loop:
            logger.debug("[RAG] [PRELOAD] 타 루프에서 프리로드 진행 중 — 스킵")
            return
        if _preload_loop is current_loop:
            lock = _preload_lock
        else:
            lock = asyncio.Lock()
            _preload_lock = lock
            _preload_loop = current_loop
    else:
        lock = asyncio.Lock()
        _preload_lock = lock
        _preload_loop = current_loop
    async with lock:
        task = _preload_task
        if task is not None and not task.done():
            # Still running — on this loop or a live foreign one. Scheduling
            # a second warmup would only duplicate work. A different target
            # model requested while this runs is picked up by the next
            # scheduling call once this task finishes (eventual re-aim).
            return
        if (
            _preload_scheduled
            and scheduled_loop is current_loop
            and _preload_target_model == target_model
        ):
            # Already scheduled (and finished) on this loop for THIS target:
            # once per loop per model. A finished task on a since-closed loop
            # must not block here — its cancellation never reset the flag, so
            # fall through and schedule fresh on the new loop.
            return
        _preload_scheduled = True
        _preload_target_model = target_model
        try:
            _preload_task = asyncio.create_task(_preload_model(target_model))
        except Exception:
            _preload_scheduled = False
            _preload_target_model = None
            logger.warning("[RAG] [PRELOAD] 프리로드 태스크 생성 실패", exc_info=True)


def _make_progress_reporter(
    on_event: Callable[[BuildEvent], Any] | None,
    on_progress: Callable[[int], Any] | None,
) -> Callable[[BuildPhase, int, str], None]:
    """타입 이벤트 + 레거시 pct 콜백을 함께 발행하는 진행률 보고자를 묶는다.

    레거시 pct 콜백은 P3에서 제거 예정이며, 그때 이 한 곳만 손보면 된다.
    """

    def report(phase: BuildPhase, pct: int, status_text: str = "") -> None:
        if on_event is not None:
            try:
                on_event(
                    BuildEvent(
                        phase=phase,
                        pct=pct,
                        detail_key=PHASE_DETAIL_KEY.get(phase, ""),
                        status=status_text,
                    )
                )
            except Exception as e:
                logger.warning(f"[RAG] [INDEX] on_event 콜백 실패 — 우회: {e}")
        emit_progress(on_progress, pct, detail=status_text)

    return report


class PipelineBuilder:
    """
    RAG 파이프라인 구축 전담 서비스.
    문서 로딩, 청크 분할, 벡터 스토어/리트리버 생성, 캐싱을 담당합니다.
    """

    def __init__(self, session_id: str) -> None:
        self.session_id = session_id

    async def build(
        self,
        file_path: str,
        file_name: str,
        embedder: Embeddings,
        on_progress: Callable[[int], Any] | None = None,
        check_cancelled: Callable[[], bool] | None = None,
        on_event: Callable[[BuildEvent], Any] | None = None,
        cancel: asyncio.Event | None = None,
        file_hash: str | None = None,
    ) -> tuple[str, bool]:
        """문서를 로드하고 RAG 파이프라인을 구축합니다.

        Args:
            file_path: PDF 파일 경로.
            file_name: 원본 파일 이름.
            embedder: 임베딩 모델 인스턴스.
            on_progress: 진행률 콜백 (0~100, 레거시 — P3에 제거 예정).
            check_cancelled: True 반환 시 asyncio.CancelledError 발생으로 중단.
            on_event: 타입 단계 이벤트 콜백 (신규 단일 계약).
            cancel: asyncio 취소 이벤트 (set 시 CancelledError로 중단).
            file_hash: 사전 계산된 파일 해시 (선택 사항).

        Returns:
            (메시지, 캐시 사용 여부) 튜플.
        """
        resolved_hash = file_hash or compute_file_hash(file_path)
        baseline = SessionManager.get(_COMMITTED_FILE_KEY, session_id=self.session_id)
        if baseline is None:
            # B1: the committed baseline comes from the explicit last-success
            # marker only. Session fields equal to this build's resolved
            # identity are the speculative pre-publish for THIS build (UI
            # fast-path), never a committed baseline. Fields that differ are
            # a prior success recorded before any marker existed (direct
            # build_pipeline callers that never published speculatively).
            cur_hash = SessionManager.get("file_hash", session_id=self.session_id)
            cur_path = SessionManager.get("pdf_file_path", session_id=self.session_id)
            if cur_hash == resolved_hash and cur_path == file_path:
                baseline = _CommittedFile(None, None, None)
            else:
                baseline = _CommittedFile(
                    file_hash=cur_hash,
                    pdf_file_path=cur_path,
                    file_name=SessionManager.get(
                        "last_uploaded_file_name", session_id=self.session_id
                    ),
                )
            SessionManager.set(
                _COMMITTED_FILE_KEY, baseline, session_id=self.session_id
            )
        # [R1b-03] 팬텀 상태 방지: PDF 로드/청킹/벡터 빌드 등 실패 가능 작업
        # 이전의 file_hash 조기 커밋을 롤백으로 감쌉니다. 빌드 실패·취소 시
        # 마지막으로 성공한 빌드의 값으로 복원해 "새 해시 + 이전 엔진" 비정상
        # 조합이 세션에 남아 옛 문서 기준으로 동작하는 팬텀 상태가 생기지 않게
        # 합니다. [T18-회귀수정] pdf_file_path/파일명도 같은 커밋 단위로 기록·복원합니다.
        # UI/API 업로드 경로는 이미 세션에 설정되지만, build_pipeline을 직접
        # 호출하는 경로(스크립트/테스트)는 비어 있어 쿼리 시점 퇴출 자기 치유
        # 재구축(get_or_build → build_fn)이 file_path=None으로 실패했습니다.
        build_owner = uuid.uuid4().hex
        SessionManager.set(
            session_id=self.session_id,
            file_hash=resolved_hash,
            pdf_file_path=file_path,
            last_uploaded_file_name=file_name,
            **{_BUILD_OWNER_KEY: build_owner},
        )

        _flashrank_warmup: asyncio.Task[None] | None = None
        if not is_test_env():
            try:
                _flashrank_warmup = asyncio.create_task(_warmup_flashranker_for_build())
            except RuntimeError:
                _flashrank_warmup = None

        try:
            result = await self._build_impl(
                file_path,
                file_name,
                embedder,
                resolved_hash,
                on_progress,
                check_cancelled,
                on_event,
                cancel,
            )
            # 첫 쿼리가 FlashRank 콜드 로드를 지불하지 않도록 빌드 반환 전에
            # 워밍 완료를 보장한다(실패는 헬퍼 내부에서 격리).
            if _flashrank_warmup is not None:
                await _flashrank_warmup
        except BaseException:
            if _flashrank_warmup is not None and not _flashrank_warmup.done():
                _flashrank_warmup.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await _flashrank_warmup
            # A newer upload can replace the session state while this worker is
            # still building. Roll back only while this build still owns the
            # state it committed at entry. The hash/path check alone cannot
            # distinguish a same-file replacement: after a newer build commits
            # the same file, this worker's pointers still look current, so also
            # require the committed identity to still be the baseline captured
            # at entry (nobody committed since this build started).
            current_hash = SessionManager.get("file_hash", session_id=self.session_id)
            current_path = SessionManager.get(
                "pdf_file_path", session_id=self.session_id
            )
            committed_now = SessionManager.get(
                _COMMITTED_FILE_KEY, session_id=self.session_id
            )
            owner_now = SessionManager.get(_BUILD_OWNER_KEY, session_id=self.session_id)
            if (
                current_hash == resolved_hash
                and current_path == file_path
                and committed_now == baseline
                and owner_now == build_owner
            ):
                # Only restore the previous committed identity when one exists.
                # On a FIRST build the baseline is empty (_CommittedFile(None,...))
                # and wiping file_hash/name/path would delete the document the
                # user just uploaded, hiding the ERROR panel + Retry and the
                # viewer (there is no prior engine to mismatch on a first build,
                # so the phantom "new hash + old engine" cannot occur here).
                if baseline.file_hash:
                    SessionManager.set(
                        file_hash=baseline.file_hash,
                        pdf_file_path=baseline.pdf_file_path,
                        last_uploaded_file_name=baseline.file_name,
                        session_id=self.session_id,
                    )
                    logger.warning(
                        "[RAG] [INDEX] 파이프라인 구축 실패 — file_hash 롤백: "
                        f"{resolved_hash!r} -> {baseline.file_hash!r}"
                    )
                else:
                    logger.warning(
                        "[RAG] [INDEX] 파이프라인 구축 실패 — 첫 빌드: 업로드된 문서 "
                        "신원 유지 (ERROR 패널/Retry/뷰어 유지)"
                    )
                SessionManager.set("is_building_rag", False, session_id=self.session_id)
            else:
                logger.warning(
                    "[RAG] [INDEX] 파이프라인 구축 실패 — 새 업로드가 세션을 소유해 "
                    f"롤백 건너뜀: {resolved_hash!r}"
                )
            raise

        # B2: a late success must not overwrite a newer build's committed
        # identity. Mirror the failure-path ownership guard: commit only
        # while this build still owns the session (owner token plus the
        # hash/path it published).
        current_hash = SessionManager.get("file_hash", session_id=self.session_id)
        current_path = SessionManager.get("pdf_file_path", session_id=self.session_id)
        owner_now = SessionManager.get(_BUILD_OWNER_KEY, session_id=self.session_id)
        if (
            current_hash == resolved_hash
            and current_path == file_path
            and owner_now == build_owner
        ):
            SessionManager.set(
                _COMMITTED_FILE_KEY,
                _CommittedFile(resolved_hash, file_path, file_name),
                session_id=self.session_id,
            )
            old_file_hash = baseline.file_hash
            if (
                old_file_hash
                and old_file_hash != resolved_hash
                and old_file_hash not in SessionManager.get_active_file_hashes()
            ):
                try:
                    await get_resource_manager().unregister_retrievers(old_file_hash)
                except Exception as e:
                    logger.warning(f"[RAG] [INDEX] 이전 리트리버 정리 실패 — 우회: {e}")
                try:
                    # 이전 문서의 좌표 캐시도 함께 정리 (신규 해시는 건드리지 않음:
                    # 신규 좌표는 load_pdf_docs 단계에서 이미 저장됨).
                    from cache.coord_cache import coord_cache

                    await coord_cache.clear_cache(old_file_hash)
                except Exception as e:
                    logger.warning(
                        f"[RAG] [CACHE] 이전 좌표 캐시 정리 실패 — 우회: {e}"
                    )
        else:
            logger.warning(
                "[RAG] [INDEX] 늦은 성공 — 새 업로드가 세션을 소유해 "
                f"커밋 건너뜀: {resolved_hash!r}"
            )
        return result

    async def _build_impl(
        self,
        file_path: str,
        file_name: str,
        embedder: Embeddings,
        file_hash: str,
        on_progress: Callable[[int], Any] | None,
        check_cancelled: Callable[[], bool] | None,
        on_event: Callable[[BuildEvent], Any] | None = None,
        cancel: asyncio.Event | None = None,
    ) -> tuple[str, bool]:
        """file_hash 커밋 이후의 실제 파이프라인 구축 본문 (실패 가능 작업)."""

        def _check() -> None:
            if cancel is not None and cancel.is_set():
                raise asyncio.CancelledError(
                    "파이프라인 구축이 사용자에 의해 취소되었습니다"
                )
            if check_cancelled is not None and check_cancelled():
                raise asyncio.CancelledError(
                    "파이프라인 구축이 사용자에 의해 취소되었습니다"
                )

        _report = _make_progress_reporter(on_event, on_progress)

        start_time = time.time()
        logger.debug(f"[RAG] [INDEX] 파이프라인 구축 시작: {file_name}")
        # Phase 0 계측: 단계별 wall-time 분리 (합계≒전체 검증용)
        _t_extract_ms = 0.0
        _t_chunk_ms = 0.0
        _t_faiss_ms = 0.0
        _t_bm25_ms = 0.0
        _t_register_ms = 0.0

        # Disk-cache identity must match the pool identity derivation
        # (round-11 pin): collapsing nameless embedders to "unknown"
        # shared one VectorStoreCache directory across distinct embedders.
        emb_model_name = _embedder_identity(embedder)
        # Retriever pool identity must match prepare_query_config_or_build's
        # derivation for the same embedder object.
        embedder_key = _embedder_identity(embedder)
        cache = VectorStoreCache(file_path, emb_model_name, file_hash=file_hash)

        # 1. 캐시 시도 (동기 파일/FAISS/BM25 I/O이므로 이벤트 루프 offload)
        if not ENABLE_VECTOR_CACHE:
            logger.info("[RAG] [INDEX] 벡터 캐시 비활성화 — 신규 인덱싱 강제")
        if ENABLE_VECTOR_CACHE:
            cache_data = await asyncio.to_thread(cache.load, embedder)
            # A cancel may land while the cache loads from disk; the hit path
            # must honor it before registering the engine as DONE.
            _check()
            if cache_data and all(x is not None for x in cache_data):
                doc_splits, vector_store, bm25_retriever = cache_data
                if doc_splits is not None:
                    logger.debug(
                        f"[RAG] [INDEX] 벡터 캐시 히트: {len(doc_splits)}개 청크 로드됨"
                    )

                    SessionManager.add_status_log(
                        "기존 분석 데이터 발견 (캐시 활용)", session_id=self.session_id
                    )
                    _report(BuildPhase.INDEXING, 90, "Loading from cache...")
                    await self._register_and_finalize(
                        file_hash,
                        vector_store,
                        bm25_retriever,
                        on_progress,
                        fresh_build=False,
                        on_event=on_event,
                        check_cancelled=check_cancelled,
                        cancel=cancel,
                        embedder_key=embedder_key,
                    )
                    _check()
                    return f"'{file_name}' 캐시 데이터 로드 완료", True

        # 2. 신규 문서 로드 (고비용 추출 진입 전 취소 확인)
        _check()
        SessionManager.add_status_log(
            f"'{file_name}' 텍스트 추출 중...", session_id=self.session_id
        )

        def _extract_progress(pct: int, detail: str = "") -> None:
            _report(BuildPhase.EXTRACTING, pct, detail or "Extracting text...")

        _t0 = time.perf_counter()
        # P3: FAISS/torch import를 추출과 중첩 — cold 첫회 5s를 크리티컬
        # 패스에서 제거한다 (추출 10s+와 오버랩).
        _faiss_warmup: asyncio.Task[None] | None = None
        try:
            _faiss_warmup = asyncio.create_task(asyncio.to_thread(_warmup_faiss_import))
        except RuntimeError:
            _faiss_warmup = None
        # [P1] HF 토크나이저 콜드 로드(측정 14~37s)를 추출과 중첩한다. UI뿐 아니라
        # API/스크립트가 PipelineBuilder를 직접 호출해도 동일하게 적용된다.
        # 테스트에서는 실제 HF 다운로드를 피하고, split 직전에 반드시 완료를 기다린다.
        _tokenizer_warmup: asyncio.Task[bool] | None = None
        if not is_test_env():
            try:
                _tokenizer_warmup = asyncio.create_task(
                    warm_embedding_tokenizer_async()
                )
            except RuntimeError:
                _tokenizer_warmup = None
        documents = await load_pdf_docs(
            file_path,
            file_name,
            on_progress=_extract_progress if on_event is not None else on_progress,
            session_id=self.session_id,
            file_hash=file_hash,
        )
        _t_extract_ms = (time.perf_counter() - _t0) * 1000.0
        # Page count alone lets an image-only (scanned) PDF pass as "Ready" with
        # nothing to retrieve. Fail on "no extractable text" instead, which is
        # the documented contract of EmptyPDFError.
        if not any((doc.page_content or "").strip() for doc in documents):
            raise EmptyPDFError(file_name)

        _report(BuildPhase.EXTRACTING, 40, "Text extraction complete")

        # [추가] 텍스트 추출 직후 및 고비용 청킹/임베딩 진입 전 취소 확인
        _check()

        # 토크나이저 워밍업이 끝난 뒤 청킹에 진입한다. 실패해도 청킹 내부의
        # 폴백 경로가 있으므로 빌드를 중단하지 않는다.
        if _tokenizer_warmup is not None:
            with contextlib.suppress(Exception):
                await _tokenizer_warmup

        # The tokenizer cold load can take tens of seconds; a cancel landing
        # while awaiting it must stop before chunking, not after it.
        _check()

        # 3. 청크 분할 (Async)
        SessionManager.add_status_log(
            "문맥 최적화 및 청크 분할 중...", session_id=self.session_id
        )
        _report(BuildPhase.CHUNKING, 45, "Splitting documents...")
        _t0 = time.perf_counter()
        doc_splits, vectors = await split_documents(
            documents, embedder=embedder, session_id=self.session_id
        )
        _t_chunk_ms = (time.perf_counter() - _t0) * 1000.0
        if not doc_splits:
            raise InsufficientChunksError()

        _report(BuildPhase.CHUNKING, 55, "Chunking complete")

        _check()

        # 4–5. 벡터 스토어 및 BM25 리트리버 병렬 생성
        SessionManager.add_status_log(
            "지식 베이스(Vector Index) 생성 중...", session_id=self.session_id
        )
        _report(BuildPhase.INDEXING, 60, "Building vector index...")

        if _faiss_warmup is not None:
            # 추출과 중첩된 import 확정 (실패해도 생성 시점에 재시도됨)
            with contextlib.suppress(Exception):
                await _faiss_warmup

        async def _timed_faiss() -> Any:
            t0 = time.perf_counter()
            try:
                return await asyncio.to_thread(
                    create_vector_store,
                    doc_splits,
                    embedder,
                    vectors=vectors,
                    session_id=self.session_id,
                )
            finally:
                nonlocal _t_faiss_ms
                _t_faiss_ms = (time.perf_counter() - t0) * 1000.0

        async def _timed_bm25() -> Any:
            t0 = time.perf_counter()
            try:
                return await asyncio.to_thread(create_bm25_retriever, doc_splits)
            finally:
                nonlocal _t_bm25_ms
                _t_bm25_ms = (time.perf_counter() - t0) * 1000.0

        vector_store, bm25_retriever = await asyncio.gather(
            _timed_faiss(), _timed_bm25()
        )

        _report(BuildPhase.INDEXING, 68, "Vector index built")
        _report(BuildPhase.INDEXING, 75, "BM25 index built")

        _check()

        # 6. 등록 및 최종화 (캐시 저장 전에 수행 — 실패 시 캐시 미저장)
        _report(BuildPhase.REGISTERING, 80, "Registering retrievers...")
        _t0 = time.perf_counter()
        await self._register_and_finalize(
            file_hash,
            vector_store,
            bm25_retriever,
            on_progress,
            fresh_build=True,
            on_event=on_event,
            check_cancelled=check_cancelled,
            cancel=cancel,
            embedder_key=embedder_key,
        )
        _t_register_ms = (time.perf_counter() - _t0) * 1000.0

        # A cancel landing during register's post-commit work (cache
        # invalidation / preload) must not be reported as success either.
        _check()

        # 7. 캐시 저장 (엔진 등록 성공 후에만 저장, 동기 I/O이므로 offload)
        if ENABLE_VECTOR_CACHE:
            await asyncio.to_thread(
                cache.save, doc_splits, vector_store, bm25_retriever
            )

        # A cancel landing during the cache save must not be reported as
        # success either (round-1 interrogate pin).
        _check()

        duration = time.time() - start_time
        logger.info(
            f"[RAG] [INDEX] 파이프라인 구축 완료: {file_name} ({duration:.2f}s)"
        )
        logger.info(
            "[RAG] [INDEX][TIMING] extract_ms=%.1f chunk_ms=%.1f "
            "faiss_ms=%.1f bm25_ms=%.1f register_ms=%.1f total_s=%.2f chunks=%d",
            _t_extract_ms,
            _t_chunk_ms,
            _t_faiss_ms,
            _t_bm25_ms,
            _t_register_ms,
            duration,
            len(doc_splits),
        )
        return f"'{file_name}' 분석 및 신규 인덱싱 완료", False

    async def _register_and_finalize(
        self,
        file_hash: str,
        vector_store: Any,
        bm25_retriever: Any,
        on_progress: Callable[[int], Any] | None = None,
        fresh_build: bool = False,
        on_event: Callable[[BuildEvent], Any] | None = None,
        check_cancelled: Callable[[], bool] | None = None,
        cancel: asyncio.Event | None = None,
        embedder_key: str | None = None,
    ) -> None:
        """생성된 리소스를 전역 풀에 등록하고 세션을 초기화합니다.

        fresh_build=True 이면 (캐시 재사용이 아닌) 실제 신규/교체 인덱싱이
        완료된 것이므로, 기존 코퍼스와 연결된 캐시/메모를 무효화합니다.
        """

        _report = _make_progress_reporter(on_event, on_progress)

        _report(BuildPhase.REGISTERING, 85, "Building graph workflow...")
        if fresh_build:
            # 신규/교체 인덱싱은 컴파일된 그래프를 재사용하면 구 코퍼스·구
            # 설정으로 고정된 stale 그래프가 등록된다. build_graph() 호출
            # 전에 캐시를 무효화해 이번 파이프라인용으로 재컴파일한다.
            # 캐시 재사용 경로(fresh_build=False)는 캐시 히트를 유지한다.
            invalidate_graph_cache()
        _, workflow = await asyncio.gather(
            get_resource_manager().register_retrievers(
                file_hash, vector_store, bm25_retriever, embedder_key=embedder_key
            ),
            build_graph(),
        )
        # A cancel may land while the gather above compiles the graph.
        # Honor it before the engine is committed via set_engine below —
        # after that point the cancelled build would report success.
        if cancel is not None and cancel.is_set():
            raise asyncio.CancelledError(
                "파이프라인 구축이 사용자에 의해 취소되었습니다"
            )
        if check_cancelled is not None and check_cancelled():
            raise asyncio.CancelledError(
                "파이프라인 구축이 사용자에 의해 취소되었습니다"
            )
        # 엔진과 file_hash 해시 메타데이터를 일관되게 캐싱합니다.
        # EngineCacheManager.get_engine이 해시 불일치(팬텀 상태)를 검출하게 합니다.
        # 지연 import: 단일 캐시 홈은 cache.vector_cache 이며,
        # 모듈 상단 import 는 rag_core 초기화 사이클(pipeline_builder->rag_core)을
        # 만들 수 있어 사용 시점에 가져온다.
        from cache.vector_cache import EngineCacheManager

        EngineCacheManager.set_engine(self.session_id, workflow, file_hash)

        # The pool entry was just replaced: session-cached retrievers from
        # a previous build of the same hash/embedder are stale (round-7
        # interrogate pin). Drop them so prepare re-derives from the pool.
        for _key in (
            "active_faiss_retriever",
            "active_bm25_retriever",
            "active_retriever_hash",
            "active_retriever_embedder_key",
            "active_retriever_store_id",
        ):
            SessionManager.delete(_key, session_id=self.session_id)

        _report(BuildPhase.REGISTERING, 95, "Graph workflow ready")

        _report(BuildPhase.REGISTERING, 100, "Complete")

        # 신규 인덱싱 시에만 무효화: 캐시 재사용 빌드는 건드리지 않음.
        if fresh_build:
            await self._invalidate_caches_on_index()

        # 모델 프리로드 (세션 선택 모델 대상, 비차단 — 첫 쿼리 콜드 스타트 완화)
        await _schedule_model_preload(
            SessionManager.get("last_selected_model", session_id=self.session_id)
        )

    async def _invalidate_caches_on_index(self) -> None:
        """신규 인덱싱 후 쿼리 캐시·grade 메모 무효화 (실패해도 커밋 차단 안 함)."""
        # (1) 세맨틱 쿼리 캐시 무효화 (T5 대응: stale 답변 방지)
        try:
            cache_mgr = get_cache_manager()
            if cache_mgr.semantic_cache is not None:
                await cache_mgr.semantic_cache.clear()
                logger.info("[RAG] [CACHE] 신규 인덱싱 — 세맨틱 쿼리 캐시 무효화 완료")
        except Exception as e:
            logger.warning(f"[RAG] [CACHE] 무효화 실패 — 우회: {e}")

        # (2) 세션별 grade 결정 메모 무효화 (T8을 위한 계약 키 사용)
        try:
            SessionManager.delete(GRADE_MEMO_KEY, session_id=self.session_id)
            logger.info("[RAG] [CACHE] 신규 인덱싱 — grade 메모 무효화 완료")
        except Exception as e:
            logger.warning(f"[RAG] [CACHE] 무효화 실패 — 우회: {e}")


async def prepare_query_config_or_build(
    session_id: str,
    model_name: str | None = None,
    build_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """LLM·임베더·리트리버 설정을 포함한 LangGraph 실행 Config를 준비합니다."""
    # 그래프 호출 전 부모 컨텍스트에 공유 버퍼를 시드한다. 각 노드는
    # copy_context()에서 실행되므로 노드 내부의 set은 형제 노드에 보이지 않는다.
    _reset_stage_timings()
    from core.model_loader import ModelManager

    session_model = SessionManager.get("last_selected_model", session_id=session_id)
    target_model = model_name or session_model or DEFAULT_OLLAMA_MODEL
    session_embedding_model = SessionManager.get(
        "last_selected_embedding_model", session_id=session_id
    )
    selected_embedding = session_embedding_model or DEFAULT_EMBEDDING_MODEL

    llm = SessionManager.get("llm", session_id=session_id)
    cached_llm_model = SessionManager.get("llm_model_name", session_id=session_id)
    embedder = SessionManager.get("embedder", session_id=session_id)
    cached_emb_model = SessionManager.get("embedder_model_name", session_id=session_id)

    need_llm = llm is None or (
        cached_llm_model is not None and cached_llm_model != target_model
    )
    # Unnamed-cache detection (round-1 interrogate pin): when the caller or
    # the session expressed a model selection but no cached name key exists,
    # compare against the loaded object's own identity. Without an expressed
    # selection a manually injected object stays untouched (compat pin).
    if (
        not need_llm
        and cached_llm_model is None
        and (model_name is not None or session_model is not None)
    ):
        actual_llm_model = model_identity(llm)
        if not actual_llm_model or actual_llm_model != target_model:
            need_llm = True

    need_embedder = embedder is None or (
        cached_emb_model is not None and cached_emb_model != selected_embedding
    )
    if (
        not need_embedder
        and cached_emb_model is None
        and session_embedding_model is not None
    ):
        actual_emb_model = model_identity(embedder)
        if not actual_emb_model or actual_emb_model != selected_embedding:
            need_embedder = True

    if need_llm and need_embedder:
        llm, embedder = await asyncio.gather(
            ModelManager.get_llm(target_model),
            ModelManager.get_embedder(selected_embedding),
        )
        SessionManager.set("llm", llm, session_id=session_id)
        SessionManager.set("llm_model_name", target_model, session_id=session_id)
        SessionManager.set("embedder", embedder, session_id=session_id)
        SessionManager.set(
            "embedder_model_name", selected_embedding, session_id=session_id
        )
    elif need_llm:
        llm = await ModelManager.get_llm(target_model)
        SessionManager.set("llm", llm, session_id=session_id)
        SessionManager.set("llm_model_name", target_model, session_id=session_id)
    elif need_embedder:
        embedder = await ModelManager.get_embedder(selected_embedding)
        SessionManager.set("embedder", embedder, session_id=session_id)
        SessionManager.set(
            "embedder_model_name", selected_embedding, session_id=session_id
        )

    file_hash = SessionManager.get("file_hash", session_id=session_id)
    if not file_hash:
        raise VectorStoreError(details={"reason": "파일 해시 없음"})

    pdf_file_path = SessionManager.get("pdf_file_path", session_id=session_id)
    coordinator = get_resource_manager()
    # Same derivation _build_impl uses when registering, so the pool lookup
    # and the post-build fetch below land on the same (hash, embedder) key.
    embedder_key = _embedder_identity(embedder)
    retriever_pool_key = coordinator.retriever_pool_key(file_hash, embedder_key)

    async def _build_and_fetch_retrievers() -> Any:
        # B3: route the self-heal rebuild through the coordinator build lock
        # (via get_retrievers below) so concurrent prepares for one hash build
        # exactly once. build_pipeline registers (vector_store, bm25) into
        # coordinator.retrievers[file_hash] itself; return that registered
        # tuple so get_or_build stores the tuple, not build_pipeline's
        # message string (the [T18-회귀수정] hazard).
        if build_fn is None:
            raise VectorStoreError(details={"reason": "빌드 함수 없음"})
        await build_fn(
            file_path=pdf_file_path,
            file_name=SessionManager.get(
                "last_uploaded_file_name", session_id=session_id
            ),
            embedder=embedder,
        )
        built = coordinator.retrievers.get(retriever_pool_key)
        if built is None:
            raise VectorStoreError(
                details={"reason": "빌드 후 리트리버 미등록", "file_hash": file_hash}
            )
        return built

    # [R1b-04] get_retrievers(내부 pin) 경유 — 진행 중인 세션의 리트리버를
    # LRU/용량 퇴출(silent eviction)에서 보호해 쿼리마다 재인덱싱되는
    # churn을 방지한다. 해제는 aquery/astream 종료 시 unpin_retrievers
    # (rag_core.py)가 담당한다 — 쿼리 스코프 pin이므로 조건 없이 해제해야
    # 하며, 단일 문서 보호는 RetrieverPool.check_memory_pressure가 담당한다.
    # build_fn이 없으면 ValueError를 None 폴백으로 흡수한다((None, None)
    # 분기로 하류가 처리) — 빌드 자체의 ValueError는 마스킹하지 않는다.
    pinned = False
    result = None
    try:
        if pdf_file_path and build_fn is not None:
            result = await coordinator.get_retrievers(
                file_hash, _build_and_fetch_retrievers, embedder_key=embedder_key
            )
        else:
            result = await coordinator.get_retrievers(
                file_hash, None, embedder_key=embedder_key
            )
        pinned = True
    except ValueError:
        if pdf_file_path and build_fn is not None:
            raise
        result = None
    try:
        vector_store, bm25_shared = result if result else (None, None)

        faiss_ret = SessionManager.get("active_faiss_retriever", session_id=session_id)
        bm25_ret = SessionManager.get("active_bm25_retriever", session_id=session_id)
        # [A1-self-heal] 세션 캐시 리트리버가 현재 file_hash와 다르면 폐기 후 재생성.
        # reset_for_new_file 누락·임베딩 변경 등 어떤 경로로 오염돼도 쿼리 설정 단계에서
        # 자기 치유된다. 해시 키는 파일 해시에서 파생된 별도 키로 약한 키와 충돌 방지.
        # 임베더 신원도 함께 본다: 같은 파일이라도 임베더가 바뀌면(핀된 풀 키는
        # hash::model-b) 옛 임베더 리트리버를 계속 서빙하면 안 된다. 기록된
        # 임베더 키가 없는 캐시(레거시/수동 주입)는 출처 불명으로 보고 폐기한다.
        stored_retriever_hash = SessionManager.get(
            "active_retriever_hash", session_id=session_id
        )
        stored_embedder_key = SessionManager.get(
            "active_retriever_embedder_key", session_id=session_id
        )
        stored_store_id = SessionManager.get(
            "active_retriever_store_id", session_id=session_id
        )
        cached_retrievers = faiss_ret or bm25_ret
        if (
            stored_retriever_hash is not None and stored_retriever_hash != file_hash
        ) or (
            cached_retrievers
            and (
                stored_retriever_hash != file_hash
                or stored_embedder_key != embedder_key
                # Same hash+embedder rebuild replaces the pool entry; a
                # session retriever derived from a different store object
                # is stale (round-7 interrogate pin). Only apply when the
                # pool actually has an entry — a pool miss must not discard
                # still-usable session retrievers (round-8 pin). Legacy
                # caches with no recorded store id are re-derived once.
                or (
                    vector_store is not None
                    and stored_store_id != stable_instance_identity(vector_store)
                )
            )
        ):
            SessionManager.set("active_faiss_retriever", None, session_id=session_id)
            SessionManager.set("active_bm25_retriever", None, session_id=session_id)
            SessionManager.delete("active_retriever_hash", session_id=session_id)
            SessionManager.delete(
                "active_retriever_embedder_key", session_id=session_id
            )
            SessionManager.delete("active_retriever_store_id", session_id=session_id)
            faiss_ret = None
            bm25_ret = None
        if not faiss_ret and vector_store:
            faiss_ret = vector_store.as_retriever(
                search_type=RETRIEVER_CONFIG.get("search_type", "similarity"),
                search_kwargs=RETRIEVER_CONFIG.get("search_kwargs", {"k": 5}),
            )
            SessionManager.set(
                "active_faiss_retriever", faiss_ret, session_id=session_id
            )

        bm25_ret = SessionManager.get("active_bm25_retriever", session_id=session_id)
        if not bm25_ret and bm25_shared:
            bm25_ret = copy.copy(bm25_shared)
            SessionManager.set("active_bm25_retriever", bm25_ret, session_id=session_id)
        if (faiss_ret or bm25_ret) and file_hash:
            SessionManager.set(
                "active_retriever_hash", file_hash, session_id=session_id
            )
            SessionManager.set(
                "active_retriever_embedder_key",
                embedder_key,
                session_id=session_id,
            )
            SessionManager.set(
                "active_retriever_store_id",
                stable_instance_identity(vector_store)
                if vector_store is not None
                else None,
                session_id=session_id,
            )

        if bm25_ret:
            bm25_ret.k = RETRIEVER_CONFIG.get("search_kwargs", {}).get("k", 5)
    except Exception:
        # D1: pin 후 후속 단계(as_retriever 등)가 실패하면 호출자의
        # finally가 실행되지 않을 수 있으므로 여기서 선해제해 누수를 방지한다.
        # (이중 unpin은 BaseResourcePool.unpin이 흡수하므로 안전.)
        if pinned:
            coordinator.unpin_retrievers(file_hash, embedder_key=embedder_key)
        raise

    # Tier1.5: 체크포인터 thread 등록 — thread 생성 단일 주입점. 상한(128)
    # 초과 시 오래된 thread부터 퇴거해 InMemorySaver 무제한 누적을 방지한다.
    try:
        from core.graph._graph_core import track_graph_thread

        track_graph_thread(session_id)
    except Exception as e:
        # thread 추적 실패는 파이프라인 준비를 막지 않는다 (관측만 남긴다).
        logger.debug(f"[RAG] 체크포인터 thread 등록 스킵 ({session_id}): {e}")

    configurable: dict[str, Any] = {
        "llm": llm,
        "session_id": session_id,
        "thread_id": session_id,
        "faiss_retriever": faiss_ret,
        "bm25_retriever": bm25_ret,
        "doc_language": SessionManager.get("doc_language", session_id=session_id),
    }
    # O2: carry the exact hash this call pinned so aquery/astream unpin that
    # hash in their finally, never a re-read session hash that a concurrent
    # upload may have replaced. Absent when nothing was pinned — callers
    # must not unpin a hash they do not own.
    if pinned:
        configurable["file_hash"] = file_hash
        # Same pinning contract for the embedder half of the pool key, so the
        # query finally unpins exactly the variant prepare pinned.
        configurable["retriever_embedder_key"] = embedder_key
    return {"configurable": configurable}
