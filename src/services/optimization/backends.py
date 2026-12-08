"""
Cache backends - unified single-module interface (Phase 1B).

Single canonical home for the cache backend layer: shared base
(``CacheEntry``/``CacheBackend`` + format constants/``_json_default``)
plus the four backend classes (``MemoryCache``/``DiskCache``/
``ObjectCache``/``SemanticCache``) and the ``SyncCacheBridge`` helper.

Behavior is frozen verbatim from the previous split modules
(``_backends_common``/``_memory``/``_disk``/``_object``/``_semantic``):
in particular ``DiskCache`` keeps non-blocking I/O via
``asyncio.to_thread`` with an incremental size counter, and
``CacheManager.set(..., persist_to_disk=False)`` still skips disk writes.

Statistics (``CacheStatistics``) stay in ``services.optimization._metrics``;
the old ``services.optimization._backends`` path is a one-phase shim.
"""

import asyncio
import contextlib
import dataclasses
import hashlib
import json
import logging
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Coroutine
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from threading import RLock
from typing import Any, Generic, TypeVar

import numpy as np

from common.similarity import normalize_vector
from common.utils import fast_hash
from services.optimization._metrics import CacheStatistics

logger = logging.getLogger(__name__)

# type vars
T = TypeVar("T")
R = TypeVar("R")

# ---------------------------------------------------------------
# cache serialization format
# ---------------------------------------------------------------
CACHE_FORMAT = "json-v2"
CACHE_FORMAT_KEY = "_fmt"


def _json_default(obj: Any) -> Any:
    """json.dump 의 default 인코더.

    지원 타입을 명시적으로 변환하고, 변환 불가능한 타입은
    조용히 문자열화하지 않고 TypeError 를 발생시켜
    무음 손상을 방지한다.
    """
    if isinstance(obj, (datetime, date)):
        return obj.isoformat()
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return dataclasses.asdict(obj)
    if isinstance(obj, set | frozenset):
        return list(obj)
    try:
        from pydantic import BaseModel

        if isinstance(obj, BaseModel):
            return obj.model_dump()
    except ImportError:
        logger.debug("pydantic unavailable; skipping BaseModel handling", exc_info=True)
    try:
        # numpy scalar -> python 네이티브
        if isinstance(obj, np.generic):
            return obj.item()
        # numpy array -> list (pickle 은 ndarray 를 그대로 직렬화했으므로 동등 보장)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
    except ImportError:
        logger.debug("numpy unavailable; skipping array handling", exc_info=True)
    msg = f"JSON 으로 직렬화할 수 없는 타입입니다: {type(obj).__name__}"
    raise TypeError(msg)


@dataclass
class CacheEntry:
    """캐시 항목"""

    key: str
    value: Any
    created_at: float
    accessed_at: float
    ttl_seconds: float
    hit_count: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def is_expired(self) -> bool:
        """TTL 만료 여부 확인"""
        if self.ttl_seconds <= 0:
            return False
        return time.time() - self.created_at > self.ttl_seconds

    def get_age(self) -> float:
        """항목 나이 (초)"""
        return time.time() - self.created_at

    def touch(self) -> None:
        """접근 시간 업데이트"""
        self.accessed_at = time.time()
        self.hit_count += 1

    def to_json_dict(self) -> dict[str, Any]:
        """안전한 JSON 직렬화용 dict 로 변환 (unsafe 역직렬화 대체)."""
        return {
            CACHE_FORMAT_KEY: CACHE_FORMAT,
            "key": self.key,
            "value": self.value,
            "created_at": self.created_at,
            "accessed_at": self.accessed_at,
            "ttl_seconds": self.ttl_seconds,
            "hit_count": self.hit_count,
            "metadata": self.metadata,
        }

    @classmethod
    def from_json_dict(cls, data: dict[str, Any]) -> "CacheEntry":
        """JSON dict → CacheEntry 복원. 포맷 불일치 시 ValueError."""
        if data.get(CACHE_FORMAT_KEY) != CACHE_FORMAT:
            msg = (
                f"지원되지 않는 캐시 포맷입니다: "
                f"{data.get(CACHE_FORMAT_KEY)!r} (expected {CACHE_FORMAT!r})"
            )
            raise ValueError(msg)
        return cls(
            key=data["key"],
            value=data["value"],
            created_at=data["created_at"],
            accessed_at=data["accessed_at"],
            ttl_seconds=data["ttl_seconds"],
            hit_count=data.get("hit_count", 0),
            metadata=data.get("metadata", {}),
        )


class CacheBackend(ABC, Generic[T]):
    """캐시 백엔드 추상 클래스"""

    @abstractmethod
    async def get(self, key: str) -> T | None:
        """값 조회"""
        pass

    @abstractmethod
    async def set(self, key: str, value: T, ttl_seconds: float = 0) -> None:
        """값 설정"""
        pass

    @abstractmethod
    async def delete(self, key: str) -> None:
        """값 삭제"""
        pass

    @abstractmethod
    async def clear(self) -> None:
        """캐시 전체 삭제"""
        pass

    @abstractmethod
    def get_stats(self) -> CacheStatistics:
        """통계 조회"""
        pass


class MemoryCache(CacheBackend[T]):
    """
    메모리 기반 캐시

    특징:
    - LRU 제거 정책
    - TTL 만료 처리
    - 메모리 사용량 추적
    - 통계 수집
    """

    def __init__(
        self,
        max_size: int = 1000,
        max_memory_mb: int = 500,
        ttl_seconds: float = 3600.0,
    ):
        self.max_size = max_size
        self.max_memory_mb = max_memory_mb
        self.default_ttl = ttl_seconds
        self.cache: dict[str, CacheEntry] = {}
        self.lock = RLock()
        self.stats = CacheStatistics()

    async def get(self, key: str) -> T | None:
        """값 조회"""
        with self.lock:
            entry = self.cache.get(key)

            if entry is None:
                self.stats.total_misses += 1
                return None

            # 만료 확인
            if entry.is_expired():
                logger.debug(f"[Cache] 만료된 항목 제거: {key}")
                self.stats.total_memory_bytes -= entry.metadata.get("size_bytes", 0)
                del self.cache[key]
                self.stats.total_misses += 1
                self.stats.total_expirations += 1
                return None

            # 접근 업데이트
            entry.touch()
            self.stats.total_hits += 1
            self.stats.update_hit_rate()

            logger.debug(f"[Cache] 캐시 히트: {key} (히트 수: {entry.hit_count})")
            return entry.value

    async def set(self, key: str, value: T, ttl_seconds: float = 0) -> None:
        """값 설정 (사이즈 추적 최적화)"""
        with self.lock:
            ttl = ttl_seconds if ttl_seconds > 0 else self.default_ttl

            # [최적화] 기존 항목이 있으면 사이즈 차감 후 제거한다. 항목을 남겨두면
            # _cleanup_if_needed 의 LRU 제거가 같은 항목을 다시 차감해
            # total_memory_bytes 가 실제 점유량보다 작아지고 메모리 상한이 무력화된다.
            if key in self.cache:
                self.stats.total_memory_bytes -= self.cache[key].metadata.get(
                    "size_bytes", 0
                )
                del self.cache[key]

            # 메모리 확인 및 정리
            self._cleanup_if_needed(value)

            # 대략적인 사이즈 계산
            import sys

            size_bytes = sys.getsizeof(value)

            entry = CacheEntry(
                key=key,
                value=value,
                created_at=time.time(),
                accessed_at=time.time(),
                ttl_seconds=ttl,
                metadata={"size_bytes": size_bytes},
            )

            self.cache[key] = entry
            self.stats.total_memory_bytes += size_bytes
            self.stats.cache_size = len(self.cache)

            logger.debug(f"[Cache] 값 저장: {key} (TTL: {ttl}초, Size: {size_bytes}B)")

    async def delete(self, key: str) -> None:
        """값 삭제 (사이즈 차감 포함)"""
        with self.lock:
            if key in self.cache:
                entry = self.cache[key]
                self.stats.total_memory_bytes -= entry.metadata.get("size_bytes", 0)
                del self.cache[key]
                self.stats.cache_size = len(self.cache)
                logger.debug(f"[Cache] 값 삭제: {key}")

    async def clear(self) -> None:
        """전체 캐시 삭제"""
        with self.lock:
            self.cache.clear()
            self.stats.cache_size = 0
            self.stats.total_memory_bytes = 0
            logger.info("[Cache] 캐시 전체 삭제")

    def get_stats(self) -> CacheStatistics:
        """통계 조회 (계산 오버헤드 최적화)"""
        with self.lock:
            stats = self.stats
            stats.cache_size = len(self.cache)

            # [최적화] 모든 항목을 순회하며 JSON 직렬화를 반복하는 대신,
            # 저장 시 계산된 total_size_bytes를 즉시 활용
            ages = [entry.get_age() for entry in self.cache.values()]
            stats.avg_age_seconds = sum(ages) / len(ages) if ages else 0
            stats.update_hit_rate()

            return dataclasses.replace(stats)

    def _cleanup_if_needed(self, new_value: T) -> None:
        """메모리 및 크기 조건에 따라 정리 (계산 최적화)"""
        # 1. 크기 초과 확인 (O(1))
        if len(self.cache) >= self.max_size:
            self._evict_lru()

        # 2. 메모리 초과 확인
        # [최적화] 매번 전체 캐시를 순회하지 않고, 새로 추가될 값의 크기만 계산
        try:
            # sys.getsizeof()는 실제 메모리 점유율을 정확히 반영하지 못하므로
            # 직렬화된 크기를 기준으로 하되, 이미 계산된 total_size_bytes를 활용
            import sys

            estimated_bytes = sys.getsizeof(new_value)
            if isinstance(new_value, (str, bytes)):
                estimated_bytes = len(new_value)
            elif isinstance(new_value, (list, dict, set, tuple)):
                estimated_bytes = len(new_value) * 8  # 대략적인 포인터 크기
            else:
                estimated_bytes = 1024
        except Exception:
            estimated_bytes = 1024  # 폴백: 1KB

        if (
            self.stats.total_memory_bytes + estimated_bytes
            > self.max_memory_mb * 1024 * 1024
        ):
            self._evict_lru()

    def _evict_lru(self) -> None:
        """LRU 항목 제거"""
        if not self.cache:
            return

        # 접근 시간이 가장 오래된 항목 찾기
        lru_key = min(self.cache.keys(), key=lambda k: self.cache[k].accessed_at)
        entry = self.cache[lru_key]
        size_bytes = entry.metadata.get("size_bytes", 0)

        del self.cache[lru_key]
        self.stats.total_memory_bytes = max(
            0, self.stats.total_memory_bytes - size_bytes
        )
        self.stats.cache_size = len(self.cache)
        self.stats.total_evictions += 1
        logger.debug(f"[Cache] LRU 제거: {lru_key} ({size_bytes}B 해제)")


class DiskCache(CacheBackend[T]):
    """
    보안 강화된 디스크 기반 캐시 (L3)

    특징:
    - 영구 저장 지원
    - CacheSecurityManager를 통한 무결성 검증 (HMAC)
    - 역직렬화 전 보안 체크
    - TTL 기반 만료 처리
    """

    def __init__(self, cache_dir: str = "./.model_cache/response_cache"):
        self.cache_dir = Path(cache_dir).resolve()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.lock = RLock()
        self.stats = CacheStatistics()

        # 보안 관리자 초기화 (공유 인스턴스 사용으로 중복 로그 방지)
        from security.cache_security import get_security_manager

        self.security_manager = get_security_manager()

    def _get_cache_path(self, key: str) -> Path:
        """키에 대한 파일 경로 생성"""
        hashed_key = hashlib.sha256(key.encode()).hexdigest()
        return self.cache_dir / f"{hashed_key}.cache"

    async def get(self, key: str) -> T | None:
        """값 조회 (보안 검증 포함)"""
        return await asyncio.to_thread(self._get_sync, key)

    def _get_sync(self, key: str) -> T | None:
        """동기 파일 조회 — 이벤트 루프 블로킹 방지를 위해 스레드에서 실행"""
        with self.lock:
            cache_file = self._get_cache_path(key)
            if not cache_file.exists():
                self.stats.total_misses += 1
                return None

            try:
                # 1. 보안 검증 (Full Verification)
                success, error = self.security_manager.full_verification(
                    str(cache_file)
                )
                if not success:
                    # [개선] 오류 성격에 따라 로그 레벨 조정
                    if "HMAC" in str(error) or "신뢰" in str(error):
                        logger.warning(
                            f"[DiskCache] 잠재적 보안 이슈로 캐시 무효화: {error}"
                        )
                    else:
                        logger.info(
                            f"[DiskCache] 유효하지 않은 캐시 항목 정리 (사유: {error})"
                        )

                    self._delete_file(cache_file)
                    self.stats.total_misses += 1
                    return None

                # 2. 안전하게 로드 (unsafe 역직렬화 미사용 — JSON 전용)
                try:
                    with open(cache_file, encoding="utf-8") as f:
                        raw = json.load(f)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    # 레거시 직렬화 파일 또는 손상된 파일 — 절대 역직렬화하지 않음
                    logger.info(
                        "[DiskCache] 레거시/손상된 캐시 파일 폐기 (JSON 파싱 실패)"
                    )
                    self._delete_file(cache_file)
                    self.stats.total_misses += 1
                    return None

                if (
                    not isinstance(raw, dict)
                    or raw.get(CACHE_FORMAT_KEY) != CACHE_FORMAT
                ):
                    # 레거시/알 수 없는 포맷 — 폐기
                    logger.info(
                        "[DiskCache] 레거시/지원되지 않는 포맷의 캐시 파일 폐기"
                    )
                    self._delete_file(cache_file)
                    self.stats.total_misses += 1
                    return None

                entry = CacheEntry.from_json_dict(raw)

                # 3. 만료 확인
                if entry.is_expired():
                    logger.debug(f"[DiskCache] 만료된 항목 제거: {key}")
                    self._delete_file(cache_file)
                    self.stats.total_misses += 1
                    self.stats.total_expirations += 1
                    return None

                entry.touch()
                self.stats.total_hits += 1
                return entry.value

            except Exception as e:
                logger.error(f"[DiskCache] 로드 오류: {e}")
                # 손상된 캐시 파일 정리 (포맷 불일치/부분 쓰기 등)
                self._delete_file(cache_file)
                self.stats.total_misses += 1
                return None

    async def set(self, key: str, value: T, ttl_seconds: float = 0) -> None:
        """값 저장 (보안 메타데이터 생성 및 권한 강제 포함)"""
        await asyncio.to_thread(self._set_sync, key, value, ttl_seconds)

    def _set_sync(self, key: str, value: T, ttl_seconds: float = 0) -> None:
        """동기 파일 저장 — 이벤트 루프 블로킹 방지를 위해 스레드에서 실행"""
        with self.lock:
            cache_file = self._get_cache_path(key)
            try:
                # 디렉토리 권한 보장
                if not self.cache_dir.exists():
                    self.cache_dir.mkdir(parents=True, exist_ok=True)
                    self.security_manager.enforce_directory_permissions(
                        str(self.cache_dir)
                    )

                entry = CacheEntry(
                    key=key,
                    value=value,
                    created_at=time.time(),
                    accessed_at=time.time(),
                    ttl_seconds=ttl_seconds if ttl_seconds > 0 else 86400.0,
                )

                # [최적화] 전체 디렉터리 스캔(glob) 대신 증분 카운터 유지 (쓰기당 O(N) 제거).
                # 카운터는 파일·메타데이터 기록이 끝난 뒤에만 올린다.
                is_new = not cache_file.exists()

                # 1. 파일 저장 — unsafe 역직렬화 대신 안전한 JSON 직렬화 (RCE 취약점 제거)
                with open(cache_file, "w", encoding="utf-8") as f:
                    json.dump(
                        entry.to_json_dict(),
                        f,
                        ensure_ascii=False,
                        indent=2,
                        default=_json_default,
                    )

                # 2. 파일 권한 강제 적용
                self.security_manager.enforce_file_permissions(str(cache_file))

                # 3. 보안 메타데이터 생성 및 저장
                metadata = self.security_manager.create_metadata_for_file(
                    str(cache_file), description=f"Cache entry: {key[:30]}"
                )
                self.security_manager.save_cache_metadata(
                    str(cache_file) + ".meta", metadata
                )
                if is_new:
                    self.stats.cache_size += 1

            except Exception as e:
                logger.error(f"[DiskCache] 저장 오류: {e}")
                # 쓰기 실패로 남은 부분 파일은 카운터가 없으므로 정리한다.
                with contextlib.suppress(OSError):
                    cache_file.unlink(missing_ok=True)
                    Path(str(cache_file) + ".meta").unlink(missing_ok=True)

    async def delete(self, key: str) -> None:
        """값 삭제"""
        await asyncio.to_thread(self._delete_sync, key)

    def _delete_sync(self, key: str) -> None:
        """동기 파일 삭제 — 이벤트 루프 블로킹 방지를 위해 스레드에서 실행"""
        with self.lock:
            self._delete_file(self._get_cache_path(key))

    async def clear(self) -> None:
        """전체 삭제"""
        await asyncio.to_thread(self._clear_sync)

    def _clear_sync(self) -> None:
        """동기 전체 삭제 — 이벤트 루프 블로킹 방지를 위해 스레드에서 실행"""
        with self.lock:
            for f in self.cache_dir.glob("*.cache*"):
                with contextlib.suppress(Exception):
                    f.unlink()
            self.stats.cache_size = 0

    def get_stats(self) -> CacheStatistics:
        """통계 조회"""
        with self.lock:
            self.stats.update_hit_rate()
            return dataclasses.replace(self.stats)

    def _delete_file(self, path: Path) -> None:
        """파일 및 메타데이터 삭제 (증분 카운터 동기화 포함)"""
        try:
            removed = False
            if path.exists():
                path.unlink()
                removed = True
            meta = Path(str(path) + ".meta")
            if meta.exists():
                meta.unlink()
            if removed and self.stats.cache_size > 0:
                self.stats.cache_size -= 1
        except Exception:
            logger.debug("Cache eviction cleanup failed", exc_info=True)


class ObjectCache(CacheBackend[T]):
    """
    객체 캐시 - 임의의 메모리 파이썬 객체 보관 (컴파일된 그래프, 파싱된
    벡터스토어 등).

    MemoryCache와 동일한 LRU/제거/TTL/락 관용구를 따르되, 값을 unsafe 역직렬화
    하지 않고 메모리에 그대로 보관한다. CacheBackend ABC를 구현하므로 모든
    메서드는 비동기(async)이다.
    """

    def __init__(
        self,
        max_size: int = 1000,
        ttl_seconds: float = 0.0,
    ):
        self.max_size = max_size
        self.default_ttl = ttl_seconds
        self.cache: dict[str, CacheEntry] = {}
        self.lock = RLock()
        self.stats = CacheStatistics()

    async def get(self, key: str) -> T | None:
        """값 조회"""
        with self.lock:
            entry = self.cache.get(key)

            if entry is None:
                self.stats.total_misses += 1
                return None

            if entry.is_expired():
                logger.debug(f"[ObjectCache] 만료된 항목 제거: {key}")
                del self.cache[key]
                self.stats.total_misses += 1
                self.stats.total_expirations += 1
                self.stats.cache_size = len(self.cache)
                return None

            entry.touch()
            self.stats.total_hits += 1
            self.stats.update_hit_rate()

            logger.debug(f"[ObjectCache] 캐시 히트: {key}")
            return entry.value

    async def set(self, key: str, value: T, ttl_seconds: float = 0) -> None:
        """값 설정 (객체는 직렬화 없이 보관)"""
        with self.lock:
            ttl = ttl_seconds if ttl_seconds > 0 else self.default_ttl

            # 크기 초과 시 LRU 제거
            if len(self.cache) >= self.max_size:
                self._evict_lru()

            entry = CacheEntry(
                key=key,
                value=value,
                created_at=time.time(),
                accessed_at=time.time(),
                ttl_seconds=ttl,
            )

            self.cache[key] = entry
            self.stats.cache_size = len(self.cache)

            logger.debug(f"[ObjectCache] 값 저장: {key} (TTL: {ttl}초)")

    async def delete(self, key: str) -> None:
        """값 삭제"""
        with self.lock:
            if key in self.cache:
                del self.cache[key]
                self.stats.cache_size = len(self.cache)
                logger.debug(f"[ObjectCache] 값 삭제: {key}")

    async def clear(self) -> None:
        """전체 캐시 삭제"""
        with self.lock:
            self.cache.clear()
            self.stats.cache_size = 0
            logger.info("[ObjectCache] 캐시 전체 삭제")

    def get_stats(self) -> CacheStatistics:
        """통계 조회 (cache_size 정확도 보장)"""
        with self.lock:
            self.stats.cache_size = len(self.cache)
            ages = [entry.get_age() for entry in self.cache.values()]
            self.stats.avg_age_seconds = sum(ages) / len(ages) if ages else 0
            self.stats.update_hit_rate()
            return dataclasses.replace(self.stats)

    def _evict_lru(self) -> None:
        """LRU 항목 제거"""
        if not self.cache:
            return

        lru_key = min(self.cache.keys(), key=lambda k: self.cache[k].accessed_at)
        del self.cache[lru_key]
        self.stats.total_evictions += 1
        self.stats.cache_size = len(self.cache)
        logger.debug(f"[ObjectCache] LRU 제거: {lru_key}")


class SyncCacheBridge:
    """
    동기식 브릿지 - 비동기 ObjectCache를 동기 컨텍스트(일반 def)에서 사용.

    Consumer인 VectorStoreCache.load/save는 평범한 def(비동기 아님)라서
    await할 수 없다. 따라서 브릿지만의 전용 이벤트 루프 + 데몬 스레드를
    두고, run_coroutine_threadsafe(...)로 비동기 메서드를 호출한다.

    전용 루프/스레드 방식은 호출자가 동기 컨텍스트에 있든 이미 실행 중인
    다른 이벤트 루프 안에 있든 어디서든 안전하다. (loop.run_until_complete는
    호출자가 이미 실행 중인 루프 안에 있으면 "This event loop is already
    running" RuntimeError를 발생시키므로 사용하지 않는다.)
    """

    def __init__(self, cache: ObjectCache[T]):
        self._cache: ObjectCache[Any] = cache
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self._loop.run_forever, daemon=True, name="SyncCacheBridge"
        )
        self._thread.start()

    def _run(self, coro: Coroutine[Any, Any, R]) -> R:
        """전용 루프/스레드에서 코루틴 실행 (호출자 루프 컨텍스트 무관)."""
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return future.result()

    def close_sync(self) -> None:
        """브릿지 전용 루프/스레드 정리."""
        if self._loop.is_running():
            self._loop.call_soon_threadsafe(self._loop.stop)
            # 스레드가 run_forever를 빠져나올 때까지 대기 후 close().
            self._thread.join(timeout=5.0)
        if not self._loop.is_closed():
            self._loop.close()

    def __del__(self) -> None:
        # __del__ 내부 리소스 정리 보조: 예외는 삼킨다.
        with contextlib.suppress(Exception):
            self.close_sync()

    def get_sync(self, key: str) -> T | None:
        """동기 조회"""
        result: T | None = self._run(self._cache.get(key))
        return result

    def set_sync(self, key: str, value: T, ttl_seconds: float = 0) -> None:
        """동기 설정"""
        self._run(self._cache.set(key, value, ttl_seconds))

    def delete_sync(self, key: str) -> None:
        """동기 삭제"""
        self._run(self._cache.delete(key))

    def clear_sync(self) -> None:
        """동기 전체 삭제"""
        self._run(self._cache.clear())


class SemanticCache(CacheBackend[T]):
    """Semantic cache - embedding-based similarity search."""

    def __init__(
        self,
        embedding_model=None,
        similarity_threshold: float = 0.95,
        max_entries: int = 500,
        ttl_seconds: float = 3600.0,
    ):
        self.embedding_model = embedding_model
        self.similarity_threshold = similarity_threshold
        self.max_entries = max_entries
        self.default_ttl = ttl_seconds
        self.embeddings: dict[str, np.ndarray] = {}
        self.cache: dict[str, CacheEntry] = {}
        self.lock = RLock()
        self.stats = CacheStatistics()
        self._cached_matrix: np.ndarray | None = None
        self._cached_keys: list[str] = []

    @property
    def cache_size(self) -> int:
        """캐시 크기"""
        return len(self.cache)

    @staticmethod
    def _extract_namespace(text: Any) -> str | None:
        """네임스페이스 접두사 추출 ('namespace:query' -> 'namespace')."""
        return text.split(":", 1)[0] if isinstance(text, str) and ":" in text else None

    def _evict_expired_entry(self, target_key: str) -> None:
        """만료된 캐시 엔트리 일괄 정리 및 통계 업데이트."""
        self._update_matrix(target_key, action="remove")
        del self.cache[target_key]
        self.embeddings.pop(target_key, None)
        self.stats.total_misses += 1
        self.stats.total_expirations += 1
        logger.debug(f"[SemanticCache] 만료된 항목 제거: {target_key}")

    def _update_matrix(self, key: str | None = None, action: str = "add") -> None:
        """캐시된 행렬 업데이트 (증분 방식)"""
        if action == "add" and key is not None:
            self._cached_keys.append(key)
            new_embedding = self.embeddings[key]
            if self._cached_matrix is None:
                self._cached_matrix = np.array([new_embedding])
            else:
                self._cached_matrix = np.vstack([self._cached_matrix, new_embedding])
        elif action == "remove" and key is not None:
            try:
                idx = self._cached_keys.index(key)
                self._cached_keys.pop(idx)
                if self._cached_matrix is not None:
                    self._cached_matrix = np.delete(self._cached_matrix, idx, axis=0)
                    if self._cached_matrix.size == 0:
                        self._cached_matrix = None
            except ValueError:
                logger.debug("Matrix row removal failed; rebuilding", exc_info=True)
        else:
            self._cached_keys = list(self.embeddings.keys())
            if not self._cached_keys:
                self._cached_matrix = None
            else:
                self._cached_matrix = np.array(
                    [self.embeddings[k] for k in self._cached_keys]
                )

    async def _embed(self, text: str) -> np.ndarray:
        """텍스트 임베딩"""
        if self.embedding_model is not None and hasattr(
            self.embedding_model, "embed_query"
        ):
            embedding = await self.embedding_model.embed_query(text)
            return np.array(embedding)

        hash_obj = hashlib.sha256(text.encode())
        hash_int = int(hash_obj.hexdigest(), 16)
        np.random.seed(hash_int % (2**32))
        return np.random.randn(384)

    def get_stats(self) -> CacheStatistics:
        """통계 조회"""
        with self.lock:
            self.stats.cache_size = len(self.cache)
            self.stats.update_hit_rate()
            return dataclasses.replace(self.stats)

    async def get(
        self,
        key: str,
        similarity_threshold: float | None = None,
        query_embedding: list | None = None,
    ) -> T | None:
        """
        의미적으로 유사한 항목 조회 (NumPy 벡터화 최적화)

        B10 최적화: query_embedding 제공 시 재임베딩을 생략한다.
        미제공 시에는 기존 계약대로 내부 ``_embed`` 로 임베딩한다 (B10 회귀 수정).
        """
        if query_embedding is None:
            # B10 회귀 수정: 임베딩을 제공하지 않은 호출(기존 API)은
            # 내부 재임베딩으로 정상 동작해야 한다 — 캐시 비활성화가 아니다.
            if not self.embedding_model or not self.embeddings:
                return None
            embed_vec = await self._embed(key)
            query_vec = normalize_vector(embed_vec, eps=1e-10)
        else:
            # 호출자 제공 벡터 사용 — `_embed` 호출 없음
            query_vec = normalize_vector(
                np.asarray(query_embedding, dtype=np.float64), eps=1e-10
            )

        with self.lock:
            threshold = similarity_threshold or self.similarity_threshold

            try:
                # [최적화] 캐시된 행렬 사용
                if self._cached_matrix is None:
                    self._update_matrix()

                if self._cached_matrix is None:
                    return None

                # D17 네임스페이스 격리: "namespace:query" 형태 키는 동일
                # 네임스페이스 후보군으로만 유사도 검색을 제한한다.
                # 문자열 접두사(file_hash)는 임베딩에서 노이즈에 불과해
                # 타 문서 키가 임계값을 쉽게 넘기기 때문이다.
                query_ns = self._extract_namespace(key)
                if query_ns is not None:
                    # 정확 일치 우선 (같은 문서·같은 질의)
                    exact_key = fast_hash(key)
                    exact_entry = self.cache.get(exact_key)
                    if exact_entry is not None:
                        orig = exact_entry.metadata.get(
                            "orig_key"
                        ) or exact_entry.metadata.get("query", "")
                        if self._extract_namespace(orig) == query_ns:
                            if exact_entry.is_expired():
                                self._evict_expired_entry(exact_key)
                                return None
                            exact_entry.touch()
                            self.stats.total_hits += 1
                            return exact_entry.value

                    allowed: list[int] = []
                    for i, ck in enumerate(self._cached_keys):
                        entry = self.cache.get(ck)
                        if entry is None:
                            continue
                        orig = entry.metadata.get("orig_key") or entry.metadata.get(
                            "query", ""
                        )
                        if self._extract_namespace(orig) == query_ns:
                            allowed.append(i)

                    if not allowed:
                        self.stats.total_misses += 1
                        return None
                    matrix = self._cached_matrix[allowed]
                    similarities = np.dot(matrix, query_vec)
                    max_pos = int(np.argmax(similarities))
                    best_similarity = similarities[max_pos]
                    best_match = self._cached_keys[allowed[max_pos]]
                else:
                    # 코사인 유사도 계산 (행렬-벡터 내적)
                    similarities = np.dot(self._cached_matrix, query_vec)

                    # 가장 유사한 항목 찾기
                    max_idx = np.argmax(similarities)
                    best_similarity = similarities[max_idx]
                    best_match = self._cached_keys[max_idx]

                # 임계값 이상인 경우 반환
                if best_similarity >= threshold:
                    entry = self.cache[best_match]
                    if entry.is_expired():
                        self._evict_expired_entry(best_match)
                        return None
                    entry.touch()
                    self.stats.total_hits += 1
                    logger.debug(f"[SemanticCache] 히트: 유사도 {best_similarity:.3f}")
                    return entry.value

                self.stats.total_misses += 1
                return None

            except Exception as e:
                logger.error(f"[SemanticCache] 조회 오류: {e}")
                self.stats.total_misses += 1
                return None

    async def set(
        self,
        key: str,
        value: T,
        ttl_seconds: float = 0,
        query_embedding: list | None = None,
    ) -> None:
        """값 저장 및 벡터 정규화

        B10 최적화: query_embedding 제공 시 재임베딩을 생략한다.
                미제공 시에는 기존 계약대로 내부 ``_embed`` 로 임베딩한다 (B10 회귀 수정).
        """
        if query_embedding is None:
            # 미설정 embedder여도 _embed는 해시 기반 벡터를 항상 반환하므로
            # 재임베딩 없이는 저장하지 않는 B10 계약은 유지하지 않는다.
            query_vec = np.asarray(await self._embed(key), dtype=np.float64)
        else:
            query_vec = np.asarray(query_embedding, dtype=np.float64)

        with self.lock:
            try:
                ttl = ttl_seconds if ttl_seconds > 0 else self.default_ttl

                if len(self.cache) >= self.max_entries:
                    self._evict_oldest()

                cache_key = fast_hash(key)

                # [최적화] 저장 시 미리 정규화하여 get 단계의 연산 감소
                norm = np.linalg.norm(query_vec)
                if norm > 0:
                    query_vec = query_vec / norm

                entry = CacheEntry(
                    key=cache_key,
                    value=value,
                    created_at=time.time(),
                    accessed_at=time.time(),
                    ttl_seconds=ttl,
                    metadata={"query": key[:100], "orig_key": key},
                )

                is_new_key = cache_key not in self.cache
                self.cache[cache_key] = entry
                self.embeddings[cache_key] = query_vec

                # [최적화] 신규 키만 O(D) 증분 추가(vstack)하고, 기존 키는
                # O(N·D) 전체 행렬 재할당 없이 해당 행을 제자리 치환한다.
                if is_new_key:
                    self._update_matrix(cache_key, action="add")
                else:
                    try:
                        idx = self._cached_keys.index(cache_key)
                        if self._cached_matrix is not None:
                            self._cached_matrix[idx] = query_vec
                        else:
                            self._update_matrix()
                    except (ValueError, IndexError):
                        self._update_matrix()

                self.stats.cache_size = len(self.cache)

            except Exception as e:
                logger.error(f"[SemanticCache] 저장 오류: {e}")

    async def delete(self, key: str) -> None:
        """값 삭제"""
        cache_key = fast_hash(key)
        with self.lock:
            if cache_key in self.cache:
                del self.cache[cache_key]
            if cache_key in self.embeddings:
                del self.embeddings[cache_key]
                self._update_matrix(cache_key, action="remove")  # 증분 삭제
            self.stats.cache_size = len(self.cache)

    async def clear(self) -> None:
        """전체 캐시 삭제"""
        with self.lock:
            self.cache.clear()
            self.embeddings.clear()
            self._cached_matrix = None
            self._cached_keys = []
            self.stats.cache_size = 0
            logger.info("[SemanticCache] 캐시 전체 삭제")

    def _evict_oldest(self) -> None:
        """가장 오래된 항목 제거"""
        if not self.cache:
            return

        oldest_key = min(self.cache.keys(), key=lambda k: self.cache[k].created_at)

        del self.cache[oldest_key]
        if oldest_key in self.embeddings:
            del self.embeddings[oldest_key]
            self._update_matrix(oldest_key, action="remove")  # 증분 삭제

        self.stats.total_evictions += 1
        logger.debug(f"[SemanticCache] 가장 오래된 항목 제거: {oldest_key}")


__all__ = [
    "CACHE_FORMAT",
    "CACHE_FORMAT_KEY",
    "CacheBackend",
    "CacheEntry",
    "DiskCache",
    "MemoryCache",
    "ObjectCache",
    "R",
    "SemanticCache",
    "SyncCacheBridge",
    "T",
    "_json_default",
]
