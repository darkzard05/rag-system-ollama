"""
Unified Resource Management System for the RAG system.
Coordinates specialized pools for Models, Retrievers, and Clients.

Layout (Phase 3A): pool primitives (BaseResourcePool, ModelPool,
RetrieverPool, ClientPool, EVICT_COOLDOWN_SECONDS) live here as the
``pools`` section, merged verbatim from ``core.resource_pools``
(eviction-order / pin-refcount / bytes semantics frozen). The old
``core.resource_pools`` path is a pure re-export shim.
``_host_pressure_exceeded`` / ``_ollama_backend_active`` stay here as the
patching seam (tests patch ``core.resource_manager.<name>``).
"""

from __future__ import annotations

import asyncio
import contextlib
import gc
import logging
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Generic, TypeVar

from common.config import (
    ENABLE_OLLAMA_PRESSURE_FALLBACK,
    HOST_PRESSURE_THRESHOLD,
    INFERENCE_CONCURRENCY_LOAD_TESTED,
    MAX_CACHED_MODELS,
    MAX_CONCURRENT_INFERENCE,
    MAX_RESOURCE_POOL_SIZE,
    MAX_RESOURCE_POOL_SIZE_BYTES,
    MODEL_CACHE_DIR,
    OLLAMA_BASE_URL,
    OLLAMA_TIMEOUT,
    RERANKER_MAX_LENGTH,
    RERANKER_MODEL_NAME,
    RERANKER_ONNX_INTRA_OP_THREADS,
)
from common.exceptions import LLMInferenceError, ResourceBuildError
from common.system_pressure import eviction_allowed, host_pressure_exceeded

T = TypeVar("T")


# [R3b-03] 빌드 실패 네거티브 캐시(회로 차단기) 상수.
# build_fn이 연속 `_BUILD_FAILURE_LIMIT`회 실패하면 `_BUILD_CIRCUIT_TTL_SECONDS` 동안
# 재빌드를 차단하고 즉시 ResourceBuildError(reason="circuit_open")를 던진다.
# → FlashRank 같은 무거운 로드가 오프라인/차단 상태에서 매 쿼리 재시도되는 지연 누적을 방지.
_BUILD_FAILURE_LIMIT = 3
_BUILD_CIRCUIT_TTL_SECONDS = 60.0

# T1 intrinsic growth bounds (GATE-1b): the dicts below previously relied only
# on call-site-cadence sweeps, so unique keys accumulated without bound.
# Caps are enforced on the write path; eviction always spares held/in-flight
# entries (correctness first — overflow is allowed when nothing is evictable).
# A _build_failures entry evicted early simply fails open (retries sooner).
_BUILD_LOCK_MAX_ENTRIES = 10
_BUILD_FAILURE_MAX_ENTRIES = 5


logger = logging.getLogger(__name__)


def _host_pressure_exceeded() -> bool:
    """동적 참조로 호스트 RAM 압력을 확인합니다.

    ``sys.modules`` 에서 모듈을 조회해 호출하므로, ``common.system_pressure`` 와
    ``src.common.system_pressure`` 별칭이 다른 객체로 매핑된 환경(conftest)에서도
    테스트 패치가 일관되게 적용됩니다 (로컬 import 는 패치 무효화).
    """
    import common.system_pressure as sp

    return sp.host_pressure_exceeded()


def _ollama_backend_active() -> bool:
    """동적 참조로 Ollama 백엔드 여부를 확인합니다.

    ``sys.modules`` 에서 모듈을 조회해 호출하므로, ``common.system_pressure`` 와
    ``src.common.system_pressure`` 별칭이 다른 객체로 매핑된 환경(conftest)에서도
    테스트 패치가 일관되게 적용됩니다 (로컬 import 는 패치 무효화).
    """
    import common.system_pressure as sp

    return sp.ollama_backend_active()


def get_effective_inference_bound(configured: int | None = None) -> int:
    """유효 동시 추론 bound를 반환합니다 (T2 파라미터화, 기본값 1 불변).

    configured가 None이면 config MAX_CONCURRENT_INFERENCE를 사용한다.
    부하 검증 게이트(INFERENCE_CONCURRENCY_LOAD_TESTED)가 False이면
    configured 값과 무관하게 1을 반환한다. 게이트 통과 후에는 VRAM 압력
    시 1로 강등, 그 외에는 configured 값을 그대로 반환한다.
    """
    bound = MAX_CONCURRENT_INFERENCE if configured is None else configured
    if bound <= 1:
        return 1
    if not INFERENCE_CONCURRENCY_LOAD_TESTED:
        logger.warning(
            "[RESOURCE] 동시 추론 %d 요청됐으나 부하 검증 게이트 미통과 — 1로 고정",
            bound,
        )
        return 1
    if host_pressure_exceeded():
        return 1
    return bound


# ============================================================================
# pools 섹션 (Phase 3A: core.resource_pools 에서 verbatim 이동, 의미 동결)
# ----------------------------------------------------------------------------
# LRU 풀(BaseResourcePool, ModelPool, RetrieverPool, ClientPool) + 퇴출 정책.
# eviction-order(가장 오래된 unpinned 1개) / pin 참조카운트 / bytes 계산식
# (ntotal*d*4 + IVF/HNSW 오버헤드) / VRAM·RAM 압력 임계값·단일문서 no-evict·
# CUDA 정리 훅을 변경 없이 유지한다. 구 resource_pools 의 Live-forwarder
# (_resource_manager_module/_LiveOllamaFlag 등)는 dedup 제거 — 본 모듈의
# 정규 바인딩(ENABLE_OLLAMA_PRESSURE_FALLBACK/_host_pressure_exceeded/
# _ollama_backend_active)을 직접 참조하므로 테스트 패치가 그대로 보인다.
# ============================================================================

# [PRESSURE] 퇴출 스로틀 상수 (초). 호스트 RAM 압력 기반 퇴출은 Ollama처럼 별도
# 프로세스 백엔드에서 파이썬 측 핸들 퇴출이 호스트 RAM을 줄이지 못해 조건이 영구히
# 참이 되어 매 호출 "퇴출→즉시 재로드" 쓰래시가 난다. 풀 인스턴스별 쿨다운으로
# 최대 빈도를 제한한다.
EVICT_COOLDOWN_SECONDS: float = 30.0


class CrossLoopAsyncLock:
    """모든 비동기 이벤트 루프 및 스레드에서 안전하게 진입 가능한 비차단 비동기 락"""

    def __init__(self):
        self._lock = threading.Lock()

    async def acquire(self) -> bool:
        state = {"acquired": False, "aborted": False}
        state_lock = threading.Lock()

        def _blocking_acquire() -> bool:
            with state_lock:
                if state["aborted"]:
                    return False
            self._lock.acquire()
            with state_lock:
                if state["aborted"]:
                    self._lock.release()
                    return False
                state["acquired"] = True
                return True

        acquire_task = asyncio.create_task(asyncio.to_thread(_blocking_acquire))
        try:
            return await asyncio.shield(acquire_task)
        except asyncio.CancelledError:
            with state_lock:
                state["aborted"] = True
                if state["acquired"]:
                    self._lock.release()
                    state["acquired"] = False
            raise

    def release(self) -> None:
        self._lock.release()

    async def __aenter__(self):
        await self.acquire()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        self.release()

    def locked(self) -> bool:
        return self._lock.locked()


class BaseResourcePool(Generic[T]):
    """
    LRU 기반의 기본 리소스 풀입니다.
    아이템 개수 및 바이트 크기 기반의 퇴출 정책을 관리합니다.
    """

    def __init__(self, name: str, item_limit: int, byte_limit: int):
        self.name = name
        self.item_limit = item_limit
        self.byte_limit = byte_limit
        self._pool: OrderedDict[str, T] = OrderedDict()
        self._pinned_keys: dict[str, int] = {}
        # pinned 키 교체 요청 보류분: 마지막 unpin에서 적용한다 (S5).
        self._pending_replacements: dict[str, T] = {}
        # pinned 키 제거 요청 보류분: 마지막 unpin에서 적용한다.
        self._pending_removals: set[str] = set()
        self._current_bytes = 0
        self._lock = threading.Lock()

    def pin(self, key: str):
        """리소스가 사용 중임을 표시하여 퇴출을 방지합니다 (참조 카운트)."""
        with self._lock:
            self._pinned_keys[key] = self._pinned_keys.get(key, 0) + 1

    def unpin(self, key: str):
        """리소스 사용 완료를 표시하여 퇴출 가능하게 합니다 (참조 카운트).

        카운트가 1→0으로 전이하면 보류 중인 교체(``put``이 pinned 키에서
        거부한 새 리소스)를 같은 락 안에서 적용한다. 키가 없던 unpin은
        보류를 적용하지 않는다 (여분의 unpin이 교체를 앞당기지 않음).
        """
        with self._lock:
            count = self._pinned_keys.get(key, 0) - 1
            if count <= 0:
                self._pinned_keys.pop(key, None)
            else:
                self._pinned_keys[key] = count
            if count == 0 and key in self._pending_removals:
                # Deferred retire wins over any deferred replacement: the
                # caller asked for this key gone (e.g. clear_session), so
                # serving a pending replacement after unpin would resurrect it.
                self._pending_removals.discard(key)
                self._pending_replacements.pop(key, None)
                if key in self._pool:
                    retired = self._pool.pop(key)
                    self._current_bytes -= self._get_resource_size(retired)
                    del retired
                return
            if count == 0 and key in self._pending_replacements:
                new_res = self._pending_replacements.pop(key)
                new_size = self._get_resource_size(new_res)
                if key in self._pool:
                    # Pop (not just discount) the old entry: leaving it in
                    # _pool lets the eviction loop subtract its bytes again.
                    self._current_bytes -= self._get_resource_size(self._pool.pop(key))
                while self._current_bytes + new_size > self.byte_limit:
                    if not self._evict_one_locked():
                        break
                self._pool[key] = new_res
                self._current_bytes += new_size

    def is_pinned(self, key: str) -> bool:
        """해당 키가 현재 사용 중(pin 카운트 > 0)인지 반환합니다."""
        with self._lock:
            return self._pinned_keys.get(key, 0) > 0

    def key_for_object(self, obj: Any) -> str:
        """풀에 저장된 객체에서 역산한 키를 반환합니다.

        동일성(identity) 매칭을 사용합니다 (모델/리트리버는 풀 내 싱글톤).
        객체가 풀에 없으면 KeyError — 호출부가 잘못된/이미 퇴출된 객체를
        전달한 경우이며, DEFAULT 키로 silently 폴백해선 안 됩니다.
        """
        with self._lock:
            for k, v in self._pool.items():
                if v is obj:
                    return k
            raise KeyError(
                f"Object {obj!r} is not present in pool '{self.name}'; "
                "cannot derive pin key (it may have been evicted)."
            )

    def _post_evict_cleanup(self) -> None:
        """퇴출 후 하위 클래스별 추가 메모리 정리 훅 (기본 no-op)."""
        pass

    def _evict_one_locked(self) -> bool:
        """가장 오래된 unpinned 리소스를 하나 퇴출합니다 (호출자가 _lock 보유 가정).

        ``put``이 용량 체크→퇴출→삽입을 하나의 임계구역에서 처리하도록
        락 외부에서 대기하지 않고 동기적으로 퇴출합니다. 하위 풀(ModelPool)은
        CUDA 정리 훅을 이 지점에서 수행할 수 있습니다.
        """
        for key in list(self._pool.keys()):
            if key in self._pinned_keys:
                continue
            res = self._pool.pop(key)
            self._current_bytes -= self._get_resource_size(res)
            logger.info(f"[{self.name}Pool] Evicting: {key}")
            del res
            self._post_evict_cleanup()
            return True
        return False

    async def _evict_one(self) -> bool:
        """가장 오래된 unpinned 리소스를 하나 퇴출합니다."""
        with self._lock:
            return self._evict_one_locked()

    def _get_resource_size(self, resource: Any) -> int:
        """리소스의 예상 메모리 점유율(bytes)을 계산합니다."""
        if isinstance(resource, tuple):
            return sum(self._get_resource_size(item) for item in resource)

        index = getattr(resource, "index", None) or resource
        if not (hasattr(index, "ntotal") and hasattr(index, "d")):
            return sys.getsizeof(resource)

        # 기본 벡터 데이터 크기 (float32 = 4 bytes)
        base_size = int(index.ntotal * index.d * 4)
        overhead = 0

        # IVF 인덱스 오버헤드 (nlist * d * 4)
        if hasattr(index, "nlist"):
            overhead += int(index.nlist * index.d * 4)

        # HNSW 인덱스 오버헤드 (ntotal * M * 4)
        if hasattr(index, "hnsw"):
            m = getattr(index.hnsw, "M", 16)
            overhead += int(index.ntotal * m * 4)
        elif hasattr(index, "M"):
            overhead += int(index.ntotal * index.M * 4)

        return base_size + overhead

    def get(self, key: str) -> T | None:
        """리소스 조회 및 LRU 순서 업데이트."""
        with self._lock:
            if key in self._pool:
                self._pool.move_to_end(key)
                return self._pool[key]
            return None

    async def put(self, key: str, resource: T) -> bool:
        """리소스 등록 및 용량 초과 시 퇴출 수행.

        용량 체크→퇴출→삽입 전체를 단일 임계구역에서 수행합니다. 이전 구현은
        용량 초과 판정과 실제 삽입 사이에 ``_lock``을 해제(``await _evict_one``
        대기)하여, 동시 ``put`` 다수가 동시에 한도를 통과해 용량 보장 계약을
        위반(초과 적재 → VRAM OOM)하는 경쟁 상태가 있었습니다.

        pinned 키의 *교체*는 거부하되 ``False``를 반환하고 새 리소스를
        보류한다 — 마지막 ``unpin``(1→0 전이)에서 적용된다. 진행 중 쿼리는
        캡처한 구 객체를 계속 사용하고, 재빌드 등록은 유실되지 않는다.
        반환값: True=즉시 등록, False=pinned라 보류됨.
        """
        resource_size = self._get_resource_size(resource)

        # pinned 리소스는 퇴출 대상이 아니므로, 퇴출로 확보 가능한 용량만 따진다.
        with self._lock:
            # A fresh put is the latest intent for this key: it supersedes a
            # deferred retire recorded while the key was pinned.
            self._pending_removals.discard(key)
            replacing = key in self._pool
            if replacing and key in self._pinned_keys:
                self._pending_replacements[key] = resource
                logger.warning(f"[{self.name}Pool] put 교체 보류 (사용 중 pin): {key}")
                return False
            if replacing:
                # Pop (not just discount) the old entry: leaving it in
                # _pool lets the eviction loop below subtract its bytes
                # a second time and corrupts _current_bytes.
                old_res = self._pool.pop(key)
                self._current_bytes -= self._get_resource_size(old_res)

            # 교체는 기존 슬롯을 재사용하므로 항목 수 제한을 적용하지 않습니다.
            # 바이트 제한은 교체 후 크기가 커진 경우에도 여전히 적용합니다.
            while (not replacing and len(self._pool) >= self.item_limit) or (
                self._current_bytes + resource_size
            ) > self.byte_limit:
                if not self._evict_one_locked():
                    # 더 이상 퇴출할 수 있는(unpinned) 리소스가 없으면 중단
                    break

            self._pool[key] = resource
            self._current_bytes += resource_size
            return True

    async def remove(self, key: str) -> bool:
        """리소스 즉시 제거. pin 중인 키는 삭제를 보류하고 False를 반환합니다.

        보류된 제거는 마지막 ``unpin``에서 적용되며, 보류 중인 교체보다
        우선합니다. ``_evict_one_locked``는 pin을 존중하지만 ``remove``는
        검사 없이 ``pop``하여 쿼리 중 pin된 리트리버가 삭제되는
        use-after-free가 가능했습니다. 명시적 제거 경로도 동일한 계약을
        따릅니다.
        """
        with self._lock:
            if key in self._pinned_keys:
                # Defer the retire to the last unpin instead of dropping it:
                # callers (clear_session unregister) do not retry, so a
                # dropped request would serve the retired key forever. The
                # retire also supersedes any deferred replacement.
                self._pending_removals.add(key)
                self._pending_replacements.pop(key, None)
                logger.warning(
                    f"[{self.name}Pool] remove 보류 (사용 중 pin, unpin 시 적용): {key}"
                )
                return False
            # 보류 교체도 함께 폐기한다 (삭제 후 unpin이 되살리지 않음).
            self._pending_removals.discard(key)
            self._pending_replacements.pop(key, None)
            if key in self._pool:
                res = self._pool.pop(key)
                self._current_bytes -= self._get_resource_size(res)
                self._pinned_keys.pop(key, None)
                del res
                return True
            return True

    def clear(self):
        """풀 전체 초기화. pin 레지스트리와 보류 교체/제거도 함께 비운다."""
        with self._lock:
            self._pool.clear()
            self._pinned_keys.clear()
            self._pending_replacements.clear()
            self._pending_removals.clear()
            self._current_bytes = 0


class ModelPool(BaseResourcePool[Any]):
    """LLM 및 임베딩 모델 전용 풀. VRAM 압력을 감지하여 퇴출을 유도합니다."""

    async def check_vram_pressure(self) -> bool:
        # ENABLE_OLLAMA_PRESSURE_FALLBACK 는 모듈 레벨 import 를 사용하므로,
        # 테스트는 core.resource_manager.ENABLE_OLLAMA_PRESSURE_FALLBACK 를 패치해
        # 동작을 격리할 수 있다 (runtime 재import 는 conftest 별칭으로 인해
        # 서로 다른 모듈 객체를 볼 수 있어 패치가 누수된다).

        try:
            # torch.cuda.memory_reserved는 이 프로세스에서 torch가 임포트되기
            # 이전에는 정의상 0(할당자가 존재하지 않음)이라 이 검사는 발동할
            # 수 없다. 그런데 콜드 torch 임포트(~5s 실측)가 직렬화되어 첫 모델
            # 빌드/프리워밍(임베더 stage)을 지연시켰므로, 미임포트 상태에서는
            # 검사 자체를 건너뛴다. 호스트 RAM 폴백 경로는 torch와 무관하다.
            if "torch" in sys.modules:
                import torch
                import torch.cuda

                if torch.cuda.is_available():
                    device = torch.cuda.current_device()
                    total = torch.cuda.get_device_properties(device).total_memory / (
                        1024**2
                    )
                    reserved = torch.cuda.memory_reserved(device) / (1024**2)
                    if (reserved / total) * 100 > 90:
                        if not eviction_allowed(self.name):
                            return False
                        logger.warning(
                            "[ModelPool] VRAM pressure detected. Triggering eviction."
                        )
                        await self._evict_one()
                        return True
            else:
                logger.debug(
                    "[ModelPool] torch 미임포트 — CUDA 압력 검사 스킵 (reserved=0)"
                )
        except Exception as e:
            logger.warning(f"VRAM check failed: {e}")

        if (
            ENABLE_OLLAMA_PRESSURE_FALLBACK
            and _ollama_backend_active()
            and _host_pressure_exceeded()
        ):
            if not eviction_allowed(self.name):
                return False
            # 주의: Ollama는 별도 프로세스라 이 핸들 evict는 호스트 RAM을 해방하지
            # 못한다. 효과 없는 퇴출→즉시 재로드(~수십 초) 비용만 발생하므로
            # 기본값은 config에서 비활성화되어 있다. 활성 시에도 쿨다운(30s)으로
            # 무한 쓰래시만 막을 뿐, 실제 메모리 반납은 Ollama keep_alive=0 호출이
            # 필요하다(후속 개선 과제).
            logger.warning(
                "[ModelPool] Host RAM pressure detected (Ollama fallback). "
                "Triggering eviction."
            )
            await self._evict_one()
            return True
        return False

    def _post_evict_cleanup(self) -> None:
        self._cleanup_cuda()

    async def _evict_one(self) -> bool:
        return await super()._evict_one()

    def _cleanup_cuda(self):
        with contextlib.suppress(Exception):
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()


class RetrieverPool(BaseResourcePool[Any]):
    """벡터 및 BM25 리트리버 전용 풀."""

    async def _evict_one(self) -> bool:
        """퇴출 후 가비지 컬렉션을 명시적으로 트리거하여 C++ 확장(FAISS) 메모리를 회수합니다."""
        success = await super()._evict_one()
        if success:
            gc.collect()
        return success

    async def check_memory_pressure(self) -> bool:
        """시스템 RAM 사용량을 확인하고 임계값 초과 시 가장 오래된 단일 리소스를 점진적으로 퇴출합니다."""
        # 단일 문서 풀에서는 퇴출할 다른 문서가 없다. 유일 문서를 퇴출하면
        # 즉시 재빌드(전체 재파싱) 루프로 이어지므로 퇴출하지 않는다.
        if len(self._pool) <= 1:
            return False
        try:
            import psutil

            mem = psutil.virtual_memory()
            if mem.percent > HOST_PRESSURE_THRESHOLD:
                if not eviction_allowed(self.name):
                    return False
                logger.warning(
                    f"[{self.name}Pool] Host RAM pressure detected ({mem.percent:.1f}% > {HOST_PRESSURE_THRESHOLD}%). "
                    "Evicting oldest unpinned retriever."
                )
                # [DEFECT-FIX] 외부 프로세스(Ollama 등)로 인해 80% 이하 도달이 불가능한 환경에서
                # 전체 캐시 풀이 전멸(Cascade Wipeout)하는 재앙을 방지하기 위해
                # 파괴적인 while 루프를 제거하고 쿨다운(30초)당 가장 오래된 1개 항목만 점진적 퇴출(Single Eviction)함.
                return await self._evict_one()
        except Exception as e:
            logger.debug(f"Memory pressure check failed: {e}")
        return False


class _LoopClientEntry:
    """루프당 하나의 async 클라이언트 슬롯 (락/클라이언트/호스트)."""

    __slots__ = ("client", "host", "lock")

    def __init__(self) -> None:
        self.lock = asyncio.Lock()
        self.client: Any = None
        self.host: str = ""


class ClientPool:
    """Ollama API 클라이언트 관리 풀. 이벤트 루프별 캐싱을 지원합니다.

    async 클라이언트는 루프별로 슬롯을 나눈다 — 단일 슬롯 + 루프 태그는
    두 루프가 동시에 들어오면 서로 다른 ``asyncio.Lock``으로 진입해
    클라이언트를 두 번 만들고 하나를 고아로 남긴다 (S6). 루프를 넘나드는
    공유는 ``_async_guard``(dict 조회/생성 전용, await를 잡지 않음)뿐이다.
    ``_async_client``/``_async_host``/``_client_loop``는 호환용 정보성 미러
    (마지막으로 만든 항목)이며 판정에 사용하지 않는다.
    """

    def __init__(self):
        self._sync_client = None
        self._async_client = None
        self._client_loop = None
        self._lock = threading.Lock()
        self._sync_host: str = ""
        self._async_host: str = ""
        self._async_by_loop: dict[Any, _LoopClientEntry] = {}
        self._async_guard = threading.Lock()

    def get_sync_client(self, host: str):
        with self._lock:
            if self._sync_host != host or self._sync_client is None:
                import ollama

                self._sync_client = ollama.Client(host=host)
                self._sync_host = host
            return self._sync_client

    async def get_async_client(self, host: str):
        import ollama

        try:
            current_loop = asyncio.get_running_loop()
        except RuntimeError:
            return ollama.AsyncClient(host=host)

        with self._async_guard:
            # 닫힌 루프 항목은 정리한다 (그 루프에서는 close를 await할 수 없음).
            for dead_loop in [loop for loop in self._async_by_loop if loop.is_closed()]:
                del self._async_by_loop[dead_loop]
            entry = self._async_by_loop.get(current_loop)
            if entry is None:
                entry = _LoopClientEntry()
                self._async_by_loop[current_loop] = entry

        # Fast path: 이 루프의 항목만 읽으므로 락 없이 반환 가능.
        if entry.client is not None and entry.host == host:
            return entry.client

        async with entry.lock:
            # Double-checked: 대기 중 다른 코루틴이 이미 재생성했을 수 있다.
            if entry.client is None or entry.host != host:
                if entry.client:
                    with contextlib.suppress(Exception):
                        await getattr(entry.client, "close", lambda: asyncio.sleep(0))()

                entry.client = ollama.AsyncClient(host=host)
                entry.host = host
                # 정보성 미러 (마지막 생성 항목)
                self._async_client = entry.client
                self._async_host = host
                self._client_loop = current_loop
            return entry.client


# [NETWORK] FlashRank 모델 다운로드 유한 타임아웃 (connect, read 초).
# flashrank 0.2.10의 Ranker._download_model_files는 requests.get(url,
# stream=True)에 timeout이 없어 정지된 다운로드가 시작 워밍업을 영구히 붙잡고
# 빌드 락을 점유한다(첫 쿼리 rerank·LLM 워밍 차단). read 타임아웃은 수신
# 청크 간 최대 대기 시간이라, 느릿하지만 살아있는 링크의 큰 모델 파일은
# 부당하게 잘리지 않는다.
_FLASHRANK_DOWNLOAD_TIMEOUT: tuple[float, float] = (10.0, 60.0)


def _download_flashrank_model(cache_dir: Path | str, model_name: str) -> None:
    """FlashRank 모델을 유한 타임아웃으로 다운로드·추출합니다.

    flashrank 0.2.10의 ``Ranker._download_model_files``를 미러링하되
    ``requests.get``에 ``timeout=_FLASHRANK_DOWNLOAD_TIMEOUT``을 추가하고,
    zip 아카이브를 항상 삭제한다 — 성공 시에는 이미 추출되었고, 실패 시에는
    다음 실행에서 완전한 다운로드인 것처럼 보이면 안 되는 부분 파일이다.
    """
    import zipfile

    import requests
    from flashrank.Config import model_url

    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    local_zip_file = cache_path / f"{model_name}.zip"
    formatted_model_url = model_url.format(model_name)

    try:
        with requests.get(
            formatted_model_url,
            stream=True,
            timeout=_FLASHRANK_DOWNLOAD_TIMEOUT,
        ) as response:
            response.raise_for_status()
            with open(local_zip_file, "wb") as fh:
                for chunk in response.iter_content(chunk_size=8192):
                    fh.write(chunk)

        with zipfile.ZipFile(local_zip_file, "r") as zip_ref:
            zip_ref.extractall(cache_path)
    finally:
        # 아카이브는 항상 제거한다. 정리 실패는 삼키지 않고 로그로 남겨
        # 지울 수 없는 파일이 조용히 실패하지 않게 한다.
        try:
            local_zip_file.unlink(missing_ok=True)
        except OSError as exc:
            logger.warning(
                "[RESOURCE] Failed to remove FlashRank archive %s: %s",
                local_zip_file,
                exc,
            )


def _build_flashranker(name: str) -> Any:
    from flashrank import Ranker

    class _BoundedDownloadRanker(Ranker):
        """flashrank의 무제한 모델 다운로드를 유한 다운로드 대체.

        베이스 ``_download_model_files``는 timeout 없는 ``requests.get(url,
        stream=True)``를 호출하므로 정지된 다운로드가 빌드 락을 쥔 채
        영구히 매달린다. 오버라이드는 ``_FLASHRANK_DOWNLOAD_TIMEOUT``을
        적용하는 ``_download_flashrank_model``로 우회한다.
        """

        def _download_model_files(self, model_name: str) -> None:
            _download_flashrank_model(self.cache_dir, model_name)

    ranker = _BoundedDownloadRanker(
        model_name=name,
        cache_dir=MODEL_CACHE_DIR,
        max_length=RERANKER_MAX_LENGTH,
    )
    # Listwise rankers have no ONNX session; leave them untouched.
    if not hasattr(ranker, "session"):
        return ranker
    try:
        import onnxruntime as ort
    except ImportError:
        # Keep the library default session when onnxruntime is unavailable.
        return ranker
    from flashrank.Config import model_file_map

    options = ort.SessionOptions()
    options.intra_op_num_threads = RERANKER_ONNX_INTRA_OP_THREADS
    ranker.session = ort.InferenceSession(
        str(ranker.model_dir / model_file_map[name]), sess_options=options
    )
    return ranker


class ResourceCoordinator:
    """
    리소스 관리 시스템의 최상위 파사드.
    각 리소스 타입별 전담 풀에 작업을 위임합니다.
    """

    _instance: ResourceCoordinator | None = None
    _lock = threading.Lock()

    def __new__(cls):
        # The singleton slot lives on ResourceCoordinator itself: assigning
        # through ``cls`` let the ResourceManager alias shadow its own
        # ``_instance`` and grow a second set of pools.
        with ResourceCoordinator._lock:
            if ResourceCoordinator._instance is None:
                instance = super().__new__(cls)
                instance._init_coordinator()
                ResourceCoordinator._instance = instance
            return ResourceCoordinator._instance

    def _init_coordinator(self):
        self.models = ModelPool(
            "Model", MAX_CACHED_MODELS, MAX_RESOURCE_POOL_SIZE_BYTES
        )
        self.retrievers = RetrieverPool(
            "Retriever", MAX_RESOURCE_POOL_SIZE, MAX_RESOURCE_POOL_SIZE_BYTES
        )
        self.clients = ClientPool()
        self._build_locks: dict[str, CrossLoopAsyncLock] = {}
        self._build_lock_refs: dict[str, int] = {}
        self._build_locks_guard = threading.Lock()
        self._in_flight: set[str] = set()
        self._build_call_counter = 0
        self._build_failures: dict[str, tuple[int, float]] = {}
        self._inference_sem_lock = threading.Lock()
        self._inference_semaphore: Any | None = None
        self._inference_semaphore_bound: int | None = 0
        self._inference_active_count: int = 0
        self._inference_held: int = 0

    def reset(self) -> None:
        """
        전체 리소스 풀을 초기화하고 세마포어를 재구성합니다.
        유닛 테스트 간 상태 격리를 위해 사용됩니다.
        """
        self.models.clear()
        self.retrievers.clear()
        self.clients = ClientPool()
        with self._build_locks_guard:
            self._build_locks.clear()
            self._build_lock_refs.clear()
            self._in_flight.clear()
            self._build_call_counter = 0
            self._build_failures.clear()
        with self._inference_sem_lock:
            self._inference_semaphore = None
            self._inference_semaphore_bound = 0
            self._inference_active_count = 0
            self._inference_held = 0

    def _get_or_create_build_lock_locked(self, key: str) -> CrossLoopAsyncLock:
        lock = self._build_locks.get(key)
        if lock is None:
            lock = CrossLoopAsyncLock()
            self._build_locks[key] = lock
            self._evict_excess_build_locks_locked()
        return lock

    def _get_build_lock(self, key: str) -> CrossLoopAsyncLock:
        with self._build_locks_guard:
            return self._get_or_create_build_lock_locked(key)

    def _acquire_build_lock_ref(self, key: str) -> CrossLoopAsyncLock:
        with self._build_locks_guard:
            self._build_lock_refs[key] = self._build_lock_refs.get(key, 0) + 1
            return self._get_or_create_build_lock_locked(key)

    def _release_build_lock_ref(self, key: str) -> None:
        with self._build_locks_guard:
            refs = self._build_lock_refs.get(key, 0) - 1
            if refs <= 0:
                self._build_lock_refs.pop(key, None)
            else:
                self._build_lock_refs[key] = refs

    def _evict_excess_build_locks_locked(self) -> None:
        excess = len(self._build_locks) - _BUILD_LOCK_MAX_ENTRIES
        if excess <= 0:
            return
        to_evict = [
            candidate
            for candidate, candidate_lock in self._build_locks.items()
            if candidate not in self._in_flight
            and candidate not in self._build_lock_refs
            and not candidate_lock.locked()
        ][:excess]
        for candidate in to_evict:
            self._build_locks.pop(candidate, None)

    def _cleanup_build_locks(self) -> None:
        """Remove build locks for keys no longer tracked in any pool.

        Keys currently being built (in-flight) or awaiting acquisition
        (_build_lock_refs) are NEVER deleted: deleting an active lock would
        let a concurrent caller acquire a fresh lock and double-build the same
        key.
        """
        active_keys: set[str] = set()
        for pool in [self.models, self.retrievers]:
            if hasattr(pool, "_pool"):
                pool_lock = getattr(pool, "_lock", None)
                if pool_lock is not None:
                    with pool_lock:
                        active_keys.update(pool._pool.keys())
                else:
                    active_keys.update(pool._pool.keys())

        with self._build_locks_guard:
            stale_keys = [
                k
                for k, lock in self._build_locks.items()
                if k not in active_keys
                and k not in self._in_flight
                and k not in self._build_lock_refs
                and not lock.locked()
            ]
            for k in stale_keys:
                del self._build_locks[k]

        if stale_keys:
            logger.debug(f"[RESOURCE] Cleaned up {len(stale_keys)} stale build locks")

    def _check_build_circuit(self, key: str) -> None:
        """[R3b-03] 실패 네거티브 캐시 판정 — 연속 실패 N회 && TTL 미경과면 즉시 차단."""
        now = time.monotonic()
        with self._build_locks_guard:
            fail_info = self._build_failures.get(key)
            if fail_info is None:
                return
            count, last_fail = fail_info
            if count >= _BUILD_FAILURE_LIMIT:
                elapsed = now - last_fail
                if elapsed < _BUILD_CIRCUIT_TTL_SECONDS:
                    raise ResourceBuildError(
                        key=key,
                        reason="circuit_open",
                        details={
                            "failures": count,
                            "ttl_seconds": _BUILD_CIRCUIT_TTL_SECONDS,
                            "remaining_seconds": round(
                                _BUILD_CIRCUIT_TTL_SECONDS - elapsed, 1
                            ),
                        },
                    )
                # TTL 경과 → 재시도 허용 (카운터 리셋)
                self._build_failures.pop(key, None)

    def _purge_expired_build_failures_locked(self, now: float) -> int:
        expired = [
            key
            for key, (_, failed_at) in self._build_failures.items()
            if now - failed_at >= _BUILD_CIRCUIT_TTL_SECONDS
        ]
        for key in expired:
            del self._build_failures[key]
        return len(expired)

    def _purge_expired_build_failures(self, now: float) -> int:
        """Drop failure records past the circuit TTL. Returns reaped count."""
        with self._build_locks_guard:
            return self._purge_expired_build_failures_locked(now)

    def _record_build_failure(self, key: str) -> None:
        """[R3b-03] 빌드 실패를 네거티브 캐시에 기록하고 회로 차단 전환을 로그로 노출."""
        now = time.monotonic()
        with self._build_locks_guard:
            self._purge_expired_build_failures_locked(now)
            count, _ = self._build_failures.get(key, (0, 0.0))
            count += 1
            self._build_failures.pop(key, None)
            self._build_failures[key] = (count, now)
            while len(self._build_failures) > _BUILD_FAILURE_MAX_ENTRIES:
                self._build_failures.pop(next(iter(self._build_failures)))
        if count >= _BUILD_FAILURE_LIMIT:
            logger.error(
                f"[RESOURCE] '{key}' 빌드 {count}회 연속 실패 — "
                f"{_BUILD_CIRCUIT_TTL_SECONDS:.0f}초 회로 차단 (재시도 → 즉시 폴백 전환)"
            )
        else:
            logger.warning(
                f"[RESOURCE] '{key}' 빌드 실패 ({count}/{_BUILD_FAILURE_LIMIT}) — 재시도 허용"
            )

    def _get_inference_semaphore(self) -> Any:
        bound = get_effective_inference_bound()
        with self._inference_sem_lock:
            if self._inference_semaphore is None or (
                self._inference_semaphore_bound is not None
                and self._inference_semaphore_bound != bound
                and self._inference_active_count == 0
                and not isinstance(self._inference_semaphore, asyncio.Semaphore)
                and not asyncio.iscoroutinefunction(
                    getattr(self._inference_semaphore, "acquire", None)
                )
            ):
                self._inference_semaphore = threading.Semaphore(bound)
                self._inference_semaphore_bound = bound
            return self._inference_semaphore

    @property
    def inference_semaphore(self) -> Any:
        return self._inference_semaphore

    @inference_semaphore.setter
    def inference_semaphore(self, sem: Any) -> None:
        with self._inference_sem_lock:
            self._inference_semaphore = sem
            self._inference_semaphore_bound = None
            self._inference_active_count = 0
            self._inference_held = 0

    async def acquire_inference_lock(self, timeout: float | None = None) -> None:
        """LLM 추론을 위한 세마포어 락을 획득합니다.

        timeout(초) 내에 획득하지 못하면 LLMInferenceError(reason="timeout")를
        발생시킵니다. 기본값은 config의 OLLAMA_TIMEOUT입니다.
        """
        sem = self._get_inference_semaphore()
        wait_seconds = timeout if timeout is not None else float(OLLAMA_TIMEOUT)

        is_async = (
            isinstance(sem, asyncio.Semaphore)
            or asyncio.iscoroutinefunction(getattr(sem, "acquire", None))
            or hasattr(getattr(sem, "acquire", None), "assert_awaited")
        )

        if is_async:
            acquired = False
            try:
                acquire_coro = sem.acquire()
                if wait_seconds is None or wait_seconds <= 0:
                    await acquire_coro
                    acquired = True
                else:
                    acquire_task = asyncio.create_task(acquire_coro)
                    try:
                        await asyncio.wait_for(
                            asyncio.shield(acquire_task), timeout=wait_seconds
                        )
                        acquired = True
                    except (TimeoutError, asyncio.CancelledError):
                        if (
                            acquire_task.done()
                            and not acquire_task.cancelled()
                            and not acquire_task.exception()
                        ):
                            sem.release()
                        else:
                            acquire_task.cancel()

                            def _cleanup_late_acquire(t: asyncio.Task) -> None:
                                if not t.cancelled() and not t.exception():
                                    sem.release()

                            acquire_task.add_done_callback(_cleanup_late_acquire)
                        raise
            except TimeoutError as e:
                raise LLMInferenceError(
                    reason="timeout",
                    details={
                        "operation": "acquire_inference_lock",
                        "timeout_seconds": wait_seconds,
                    },
                ) from e
            except Exception:
                if acquired:
                    sem.release()
                raise
            self._inference_held += 1
            return

        state = {"acquired": False, "aborted": False}
        state_lock = threading.Lock()

        def _blocking_acquire() -> bool:
            ok = sem.acquire(
                timeout=max(0.001, wait_seconds) if wait_seconds > 0 else None
            )
            with state_lock:
                if ok:
                    if state["aborted"]:
                        sem.release()
                        return False
                    state["acquired"] = True
                    return True
                return False

        try:
            success = await asyncio.to_thread(_blocking_acquire)
            if not success:
                raise LLMInferenceError(
                    reason="timeout",
                    details={
                        "operation": "acquire_inference_lock",
                        "timeout_seconds": wait_seconds,
                    },
                )
            with self._inference_sem_lock:
                self._inference_active_count += 1
                self._inference_held += 1
        except asyncio.CancelledError:
            with state_lock:
                state["aborted"] = True
                if state["acquired"]:
                    sem.release()
            raise

    def release_inference_lock(self) -> None:
        """획득한 LLM 추론 락을 해제합니다."""
        sem = self._inference_semaphore
        if sem is None:
            return

        is_async = (
            isinstance(sem, asyncio.Semaphore)
            or asyncio.iscoroutinefunction(getattr(sem, "acquire", None))
            or hasattr(getattr(sem, "acquire", None), "assert_awaited")
        )
        if is_async:
            with contextlib.suppress(ValueError):
                sem.release()
            if self._inference_held > 0:
                self._inference_held -= 1
            return

        with self._inference_sem_lock:
            if self._inference_active_count > 0:
                self._inference_active_count -= 1
            if self._inference_held > 0:
                self._inference_held -= 1
            if self._inference_semaphore is not None:
                with contextlib.suppress(ValueError):
                    self._inference_semaphore.release()

    @asynccontextmanager
    async def inference_session(self, timeout: float | None = None):
        """
        LLM 추론을 위한 컨텍스트 매니저입니다.
        진입 시 락을 획득하고, 종료 시 자동으로 락을 해제합니다.
        """
        await self.acquire_inference_lock(timeout)
        try:
            yield
        finally:
            self.release_inference_lock()

    async def get(self, pool_name: str, key: str | None) -> Any | None:
        """Retrieves a resource from the specified pool."""
        if not key:
            return None

        # Pool mapping
        pools = {
            "models": self.models,
            "retrievers": self.retrievers,
        }
        pool = pools.get(pool_name)
        if pool:
            return pool.get(key)
        return None

    async def _get_or_build_entry(
        self,
        pool: BaseResourcePool[Any],
        key: str,
        build_fn: Callable[..., Any] | None,
        pin: bool,
        *args: Any,
        **kwargs: Any,
    ) -> tuple[Any, str]:
        """단일 SSoT 비동기 빌드/핀 조율 코어.

        ``pin``이 True이면 풀 락 임계구역 안에서(pool.put 직후, await 없이)
        원자적으로 ``pool.pin(key)``을 수행해 acquire↔pin 사이의 use-after-free
        퇴출 경쟁을 막는다. 모든 반환은 ``(resource, key)``.
        """
        # 캐시 히트/회로/압력 순서 (S3+S4): 히트는 압력·회로 검사 없이 반환한다.
        # 회로 차단과 압력 퇴출은 모두 *미스*일 때만 적용한다 — 풀에 있는
        # 리소스를 요청해 놓고 회로로 거부하거나, 압력 검사로 그 항목을
        # 퇴출한 뒤 즉시 재빌드하는 churn (퇴출→재로드 무한 반복)을 막는다.

        # ``pin``은 선택적 기능이다: FakePool 등 pin이 없는 duck-typed 풀도
        # 허용한다(단위 테스트 호환). pin이 없으면 핀 없이 그대로 진행한다.
        can_pin = pin and hasattr(pool, "pin")

        lock = self._acquire_build_lock_ref(key)
        try:
            async with lock:
                with self._build_locks_guard:
                    self._in_flight.add(key)
                    self._build_call_counter += 1
                    should_cleanup = self._build_call_counter >= 50
                    if should_cleanup:
                        self._build_call_counter = 0
                try:
                    if should_cleanup:
                        self._cleanup_build_locks()

                    res = pool.get(key)
                    if res is not None:
                        # 히트는 성공으로 간주해 실패 기록을 지운다 (풀 밖 등록
                        # 경로 register_retrievers 성공분도 회로에서 풀어준다).
                        with self._build_locks_guard:
                            self._build_failures.pop(key, None)
                        if can_pin:
                            pool.pin(key)
                        return res, key

                    # [R3b-03] 실패 네거티브 캐시 — 미스에서만, 빌드 직전에 검사.
                    # 회로가 열려 있으면 빌드할 일이 없으므로 압력 퇴출도 하지 않는다.
                    self._check_build_circuit(key)

                    # [Proactive Eviction] Only on a miss that will actually
                    # build. A present entry is never evicted just to be
                    # immediately rebuilt (churn loop).
                    if pool is self.models:
                        await self.models.check_vram_pressure()
                    elif pool is self.retrievers:
                        await self.retrievers.check_memory_pressure()

                    if build_fn is None:
                        raise ValueError(
                            f"Resource '{key}' not found in {pool.name} and no build_fn provided."
                        )

                    try:
                        if asyncio.iscoroutinefunction(build_fn):
                            res = await build_fn(*args, **kwargs)
                        else:
                            # [이벤트 루프 차단 방지] 무거운 sync 모델 로드는 워커 스레드에서 실행
                            res = await asyncio.to_thread(build_fn, *args, **kwargs)
                    except Exception:
                        self._record_build_failure(key)
                        raise
                    with self._build_locks_guard:
                        self._build_failures.pop(key, None)
                    # put() already holds _lock internally; pin() also acquires it,
                    # so do NOT wrap pin in a second `with pool._lock` (non-reentrant
                    # threading.Lock would deadlock). Atomicity is preserved: this
                    # coroutine runs put() then pin() with no await in between.
                    await pool.put(key, res)
                    if can_pin:
                        pool.pin(key)
                    return res, key
                finally:
                    with self._build_locks_guard:
                        self._in_flight.discard(key)
        finally:
            self._release_build_lock_ref(key)

    async def get_or_build(
        self,
        pool: BaseResourcePool[Any],
        key: str,
        build_fn: Callable[..., Any] | None = None,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        """
        Retrieves a resource or builds it atomically if not present.
        If build_fn is None and resource is missing, raises ValueError.
        """
        res, _ = await self._get_or_build_entry(
            pool, key, build_fn, False, *args, **kwargs
        )
        return res

    async def get_or_pin(
        self,
        pool: BaseResourcePool[Any],
        key: str,
        build_fn: Callable[..., Any] | None = None,
        *args: Any,
        **kwargs: Any,
    ) -> tuple[Any, str]:
        """Acquire + pin atomically (fixes use-after-free eviction race).

        Delegates to ``_get_or_build_entry``; the pin happens inside the pool's
        ``_lock`` critical section right after the object is fetched/inserted,
        so no concurrent ``check_vram_pressure`` can evict the key in the gap
        between acquire and a separate caller-side pin.
        Returns ``(resource, key)``; caller must ``unpin(key)`` when done.
        """
        return await self._get_or_build_entry(
            pool, key, build_fn, True, *args, **kwargs
        )

    async def get_llm(self, model_name: str, **kwargs) -> Any:
        from core.model_loader import load_llm

        res = await self.get_or_build(
            self.models, f"llm_{model_name}", load_llm, model_name
        )
        return res.bind(**kwargs) if kwargs else res

    async def get_embedder(self, model_name: str | None = None) -> Any:
        from common.config import DEFAULT_EMBEDDING_MODEL
        from core.model_loader import load_embedding_model

        name = model_name or DEFAULT_EMBEDDING_MODEL
        return await self.get_or_build(self.models, name, load_embedding_model, name)

    async def get_llm_for_session(
        self, session_id: str = "default", model_name: str | None = None, **kwargs
    ) -> Any:
        # [R10] LAZY import: SessionManager imports streamlit at module top;
        # importing it here avoids a circular import and keeps Streamlit out of core.
        from common.config import DEFAULT_OLLAMA_MODEL
        from core.session import SessionManager

        current_model = SessionManager.get("last_selected_model", session_id=session_id)
        target_model = model_name or current_model or DEFAULT_OLLAMA_MODEL

        # [R7] 세션별 모델 전환 로그
        if current_model and current_model != target_model:
            logger.info(
                f"[MODEL] [SWITCH] LLM 전환 (Session: {session_id}) | {current_model} -> {target_model}"
            )

        # [R16] POOLING: delegate to the EXISTING name-keyed LRU pool
        # (f"llm_{target_model}"). Do NOT re-key by session_id.
        llm = await self.get_llm(target_model, **kwargs)
        SessionManager.set("last_selected_model", target_model, session_id=session_id)
        return llm

    async def get_embedder_for_session(
        self, session_id: str = "default", model_name: str | None = None
    ) -> Any:
        # [R10] LAZY import: SessionManager imports streamlit at module top;
        # importing it here avoids a circular import and keeps Streamlit out of core.
        from common.config import DEFAULT_EMBEDDING_MODEL
        from core.session import SessionManager

        current_embedder = SessionManager.get(
            "last_selected_embedding_model", session_id=session_id
        )
        target_model = model_name or current_embedder or DEFAULT_EMBEDDING_MODEL

        # [R7] 세션별 임베딩 모델 전환 로그
        if current_embedder and current_embedder != target_model:
            logger.info(
                f"[MODEL] [SWITCH] 임베딩 모델 전환 (Session: {session_id}) | {current_embedder} -> {target_model}"
            )

        # [R16] POOLING: delegate to the EXISTING name-keyed LRU pool (model name).
        embedder = await self.get_embedder(target_model)
        SessionManager.set(
            "last_selected_embedding_model", target_model, session_id=session_id
        )
        return embedder

    async def get_flashranker(self, model_name: str | None = None) -> Any:
        target = model_name or RERANKER_MODEL_NAME
        return await self.get_or_build(
            self.models, f"flashrank_{target}", _build_flashranker, target
        )

    # --- 사용부 컨텍스트 매니저: get_or_pin 이 원자 획득+pin, CM 은 unpin 만. ---
    # 풀 객체를 이미 가진 호출부는 embedder=/ranker= 전달(key_for_object 역산,
    # 풀 밖 객체면 KeyError). 아니면 model_name 으로 획득.

    @asynccontextmanager
    async def use_embedder(
        self, model_name: str | None = None, embedder: Any | None = None
    ):
        if embedder is not None:
            # Pin only when the embedder is a pool-managed resource. Callers may
            # pass an external (e.g. test/mock) embedder that is never subject to
            # pool eviction; pinning it would raise KeyError via key_for_object.
            try:
                key = self.models.key_for_object(embedder)
            except KeyError:
                key = None
            if key is not None:
                self.models.pin(key)
            emb = embedder
        else:
            from common.config import DEFAULT_EMBEDDING_MODEL
            from core.model_loader import load_embedding_model

            name = model_name or DEFAULT_EMBEDDING_MODEL
            emb, key = await self.get_or_pin(
                self.models, name, load_embedding_model, name
            )
        try:
            yield emb
        finally:
            if key is not None:
                self.models.unpin(key)

    @asynccontextmanager
    async def use_llm(self, model_name: str, **kwargs):
        key = f"llm_{model_name}"
        from core.model_loader import load_llm

        llm, _ = await self.get_or_pin(self.models, key, load_llm, model_name, **kwargs)
        try:
            yield llm
        finally:
            self.models.unpin(key)

    @asynccontextmanager
    async def use_flashranker(
        self, model_name: str | None = None, ranker: Any | None = None
    ):
        target = model_name or RERANKER_MODEL_NAME
        key = f"flashrank_{target}"
        if ranker is not None:
            # Pin only when the ranker is a pool-managed resource; external
            # (test/mock) rankers are never evicted, so key_for_object raises.
            try:
                k2 = self.models.key_for_object(ranker)
            except KeyError:
                k2 = None
            if k2 is not None:
                self.models.pin(k2)
            rk = ranker
        else:
            rk, k2 = await self.get_or_pin(self.models, key, _build_flashranker, target)
        try:
            yield rk
        finally:
            if k2 is not None:
                self.models.unpin(k2)

    @staticmethod
    def retriever_pool_key(file_hash: str, embedder_key: str | None = None) -> str:
        """Pool key for one (document, embedder) retriever variant.

        The disk vector cache already namespaces by embedding model; the
        in-memory pool must too, or an embedding-model swap silently serves
        vectors built by the previous embedder. ``embedder_key=None`` keeps
        the legacy bare file_hash key for direct pool callers.
        """
        if embedder_key:
            return f"{file_hash}::{embedder_key}"
        return file_hash

    async def get_retrievers(
        self,
        file_hash: str,
        build_fn: Callable[..., Any] | None,
        *args: Any,
        embedder_key: str | None = None,
        **kwargs: Any,
    ) -> tuple[Any, Any]:
        key = self.retriever_pool_key(file_hash, embedder_key)
        res = await self.get_or_build(self.retrievers, key, build_fn, *args, **kwargs)
        self.retrievers.pin(key)
        return res

    def unpin_retrievers(self, file_hash: str, embedder_key: str | None = None):
        """사용이 끝난 리트리버의 핀을 해제하여 퇴출 가능하게 합니다."""
        self.retrievers.unpin(self.retriever_pool_key(file_hash, embedder_key))

    async def register_retrievers(
        self,
        file_hash: str,
        vector_store: Any,
        bm25_retriever: Any,
        embedder_key: str | None = None,
    ) -> bool:
        # 새로 빌드된 리트리버를 등록 단계에서 자체 퇴출하지 않는다.
        # 호스트 압력은 get_or_build 에서 부재 시에만 처리한다.
        # pinned 키 교체면 False(보류) — 마지막 unpin에서 적용된다.
        key = self.retriever_pool_key(file_hash, embedder_key)
        return await self.retrievers.put(key, (vector_store, bm25_retriever))

    async def unregister_retrievers(
        self, file_hash: str, embedder_key: str | None = None
    ) -> bool:
        if embedder_key:
            return await self.retrievers.remove(
                self.retriever_pool_key(file_hash, embedder_key)
            )
        # No embedder named: retire every variant of this document (clear /
        # new-upload cleanup owns the whole file_hash, not one embedder).
        with self.retrievers._lock:
            keys = [
                k
                for k in self.retrievers._pool
                if k == file_hash or k.startswith(f"{file_hash}::")
            ]
        removed_all = True
        for key in keys:
            if not await self.retrievers.remove(key):
                removed_all = False
        return removed_all

    def get_client(self, host: str):
        return self.clients.get_sync_client(host)

    async def get_async_client(self, host: str):
        return await self.clients.get_async_client(host)

    async def clear_vram(self):
        # Ollama 모델 언로드 API 호출
        import ollama

        client = ollama.Client(host=OLLAMA_BASE_URL)
        with self.models._lock:
            model_keys = list(self.models._pool.keys())
        for key in model_keys:
            if key.startswith("llm_"):
                model_name = key.replace("llm_", "")
                with contextlib.suppress(Exception):
                    client.generate(model=model_name, keep_alive=0)

        self.models.clear()
        self._cleanup_build_locks()
        gc.collect()

    async def clear_all(self):
        self.models.clear()
        self.retrievers.clear()
        self._cleanup_build_locks()
        gc.collect()

    def get_faiss_gpu_resources(self):
        import faiss

        return getattr(faiss, "StandardGpuResources", lambda: None)()


# Backward Compatibility Alias
class ResourceManager(ResourceCoordinator):
    """기존 ResourceManager 호출을 위해 ResourceCoordinator를 상속받아 제공합니다."""

    pass


def get_resource_manager() -> ResourceCoordinator:
    return ResourceManager()


__all__ = [
    "BaseResourcePool",
    "ClientPool",
    "CrossLoopAsyncLock",
    "EVICT_COOLDOWN_SECONDS",
    "ModelPool",
    "ResourceCoordinator",
    "ResourceManager",
    "RetrieverPool",
    "get_resource_manager",
]
