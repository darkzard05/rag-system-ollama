"""
PDF 단어 좌표(word_coords)를 위한 사이드 캐시 매니저.
벡터 저장소의 메타데이터 비대화를 방지하기 위해 좌표 데이터를 SQLite에 별도로 저장하고 관리합니다.

이벤트 루프 독립성:
CoordCacheManager는 전용 owner 이벤트 루프 스레드를 보유합니다.
모든 async 진입점은 호출자 루프와 무관하게 owner 루프로 라우팅되므로,
AsyncWorker 루프(인덱싱)와 FastAPI 루프(쿼리) 등 서로 다른 루프에서
동시에 접근해도 "attached to a different loop" 오류가 발생하지 않습니다.
"""

import asyncio
import contextlib
import hashlib
import logging
import sqlite3
import threading
import time
from collections.abc import AsyncIterator, Callable, Coroutine
from typing import Any

import aiosqlite
import orjson

from common.config import PROJECT_ROOT
from common.exceptions import CoordCacheReadError
from common.utils import finite_coord_value, strict_page_int

MAX_CACHE_SIZE_MB = 500
CACHE_TTL_DAYS = 7
_EVICTION_INTERVAL_SECONDS = 1800  # 30 minutes
_EVICTION_BATCH_SIZE = 128  # [R1b-07] 크기 상한 초과 시 사이클당 삭제 행 수
_CONNECTION_MAX_AGE = 300  # 5분: 연결 최대 생존 시간 (초)
_CONNECTION_HEALTH_CHECK_INTERVAL = 30  # 30초: 헬스체크 간격
_WRITE_BEHIND_QUEUE_MAX = 5000  # 백그라운드 큐 최대 대기 항목 (메모리 바운드)
_WRITE_MAX_ATTEMPTS = 3  # 일시적 DB 락에 대한 재시도 횟수
_WRITE_RETRY_BASE_DELAY = 0.05  # 첫 재시도 대기(초), 이후 선형 증가

logger = logging.getLogger(__name__)

# 캐시 디렉토리 및 DB 설정
COORD_CACHE_DIR = PROJECT_ROOT / ".model_cache" / "coord_cache"
COORD_CACHE_DB = COORD_CACHE_DIR / "coords.db"

# TTL lives in the SQL, not in each caller. Every payload-serving read of
# ``coords`` / ``annotation_memo`` uses one of these queries, so a new read path
# copied from an existing one cannot silently serve expired rows (RT-R1-001,
# ADV-R2-004, 2b64bf2 class). ``tests/unit/test_coord_ttl_gate.py`` rejects any
# serving SELECT that omits this predicate, so a future read path that inlines
# its own SQL fails CI instead of serving stale highlights.
_TTL_PREDICATE_SQL = "CAST(created_at AS REAL) >= ?"

_COORD_SELECT_SQL = (
    "SELECT coords FROM coords "
    "WHERE file_hash = ? AND page_num = ? "
    "AND CAST(created_at AS REAL) >= ?"
)
_COORD_BATCH_SELECT_SQL = (
    "SELECT page_num, coords FROM coords "
    "WHERE file_hash = ? AND page_num IN ({placeholders}) "
    "AND CAST(created_at AS REAL) >= ?"
)
_MEMO_SELECT_SQL = (
    "SELECT annotations FROM annotation_memo "
    "WHERE file_hash = ? AND page_num = ? AND normtext_hash = ? "
    "AND CAST(created_at AS REAL) >= ?"
)


def _ttl_cutoff() -> float:
    """Oldest ``created_at`` still considered fresh (shared by every read)."""
    return time.time() - CACHE_TTL_DAYS * 86400


def to_coord5(word: Any) -> Any:
    """단어 좌표를 캐시 저장 규격 5-tuple ``(x0, y0, x1, y1, word)``로 정규화합니다.

    좌표 캐시에는 추출 경로별로 서로 다른 튜플 길이가 유입될 수 있어
    (pymupdf4llm ``extractWORDS()`` 8-tuple ``(x0, y0, x1, y1, word, block, line, word_no)``
    vs C-엔진/하이드레이터 5-tuple), 저장 전에 한 번에 통일합니다.
    dict 형식(테스트/기존 캐시 항목)은 그대로 통과시켜 하위 호환을 유지합니다.
    """
    if isinstance(word, (tuple, list)) and len(word) >= 5:
        return (word[0], word[1], word[2], word[3], word[4])
    return word


_ANNOTATION_MEMO_DDL = """
    CREATE TABLE IF NOT EXISTS annotation_memo (
        file_hash TEXT,
        page_num INTEGER,
        normtext_hash TEXT,
        annotations BLOB,
        created_at REAL,
        PRIMARY KEY (file_hash, page_num, normtext_hash)
    )
"""

_ANNOTATION_MEMO_INDEX_DDL = (
    "CREATE INDEX IF NOT EXISTS idx_annotation_memo_created_at "
    "ON annotation_memo(created_at)"
)


def memo_norm_hash(text: str) -> str:
    """어노테이션 메모 키용 정규화 텍스트 해시를 반환합니다 (Task3 prefetch 호환).

    정규화(소문자 + 공백 붕괴)는 멱등하므로 원문/소문자 어느 쪽을 넘겨도
    동일한 키가 산출됩니다. 보안 식별자가 아니므로 MD5 16 hex를 사용합니다
    (``common.utils.fast_hash`` 와 동일 규격).
    """
    normalized = " ".join(str(text).lower().split())
    if not normalized:
        return "0" * 16
    return hashlib.md5(
        normalized.encode(errors="ignore"), usedforsecurity=False
    ).hexdigest()[:16]


def _memo_page_int(raw_page: Any) -> int | None:
    """Strict memo page parse via the shared ``strict_page_int`` parser.

    Memo rows may carry legacy/0-based pages, so parsing is shared but the
    sign policy is relaxed (``allow_nonpositive=True``): the caller
    compares the result for equality with the expected page and drops
    mismatches, so a nonpositive value never reaches rendering. Integral
    forms only, never raises — ``int(inf)`` raises OverflowError and
    ``int(1.9)`` truncates, so both are rejected by the shared parser.
    """
    return strict_page_int(raw_page, allow_nonpositive=True)


def _valid_annotation_boxes(
    payload: object, page_num: int
) -> list[dict[str, Any]] | None:
    """Memo payload guard shared by every memo read/write path.

    A stored payload crosses a JSON boundary, so a legacy or corrupt row can
    carry another page's boxes, negative geometry, or non-finite values
    (``inf``/``nan`` serialize to ``null``). Drop every entry whose stated
    page or geometry is wrong or non-finite so no caller can serve it
    verbatim. Fields an entry does not state are left untouched: producers
    always write full boxes, and partial shorthand payloads remain opaque
    cache mechanics for their callers.
    """
    if not isinstance(payload, list):
        return None
    valid: list[dict[str, Any]] = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        box_page: int | None = None
        if "page" in item:
            box_page = _memo_page_int(item.get("page"))
            if box_page is None or box_page != page_num:
                continue
        geometry: dict[str, float] = {}
        ok = True
        for key in ("x", "y", "width", "height"):
            if key not in item:
                continue
            parsed = finite_coord_value(item.get(key))
            if parsed is None:
                ok = False
                break
            geometry[key] = parsed
        if not ok:
            continue
        if (
            geometry.get("x", 0.0) < 0
            or geometry.get("y", 0.0) < 0
            or geometry.get("width", 1.0) <= 0
            or geometry.get("height", 1.0) <= 0
        ):
            continue
        box = dict(item)
        if box_page is not None:
            box["page"] = box_page
        box.update(geometry)
        valid.append(box)
    return valid


class CoordCacheManager:
    """단어 좌표 데이터를 SQLite에 캐싱하고 관리하는 클래스 (싱글톤)."""

    _instance: "CoordCacheManager | None" = None
    _owner_start_lock = threading.Lock()

    _conn: aiosqlite.Connection | None
    _conn_lock: asyncio.Lock
    _db_lock: asyncio.Lock
    _conn_created_at: float
    _conn_db_path: str | None
    _last_health_check: float
    _conn_healthy: bool
    _queue: asyncio.Queue
    _worker_task: asyncio.Task | None
    _eviction_task: asyncio.Task | None
    _schema_ready: bool
    _schema_ready_db: str | None
    _eviction_started: bool
    _owner_loop: asyncio.AbstractEventLoop | None
    _owner_thread: threading.Thread | None
    _write_generations: dict[str, int]
    _global_write_generation: int
    _sync_local: threading.local
    _sync_conns: set[sqlite3.Connection]
    _sync_conns_lock: threading.Lock
    _sync_write_lock: threading.Lock

    def __new__(cls) -> "CoordCacheManager":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._conn = None
            cls._instance._conn_lock = asyncio.Lock()
            cls._instance._db_lock = asyncio.Lock()
            cls._instance._conn_created_at = 0
            cls._instance._conn_db_path = None
            cls._instance._last_health_check = 0
            cls._instance._conn_healthy = False
            cls._instance._queue = asyncio.Queue(maxsize=_WRITE_BEHIND_QUEUE_MAX)
            cls._instance._worker_task = None
            cls._instance._eviction_task = None
            cls._instance._schema_ready = False
            cls._instance._schema_ready_db = None
            cls._instance._eviction_started = False
            cls._instance._owner_loop = None
            cls._instance._owner_thread = None
            cls._instance._write_generations = {}
            cls._instance._global_write_generation = 0
            cls._instance._sync_local = threading.local()
            cls._instance._sync_conns = set()
            cls._instance._sync_conns_lock = threading.Lock()
            cls._instance._sync_write_lock = threading.Lock()
        return cls._instance

    def _create_schema_sync(self) -> None:
        """DB 디렉토리 및 테이블을 동기로 생성합니다 (스레드 실행용)."""
        if not COORD_CACHE_DIR.exists():
            COORD_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            logger.info(f"좌표 캐시 디렉토리 생성: {COORD_CACHE_DIR}")

        with sqlite3.connect(COORD_CACHE_DB) as conn:
            # WAL is a persistent property of the DB file; once set here the
            # sync write paths inherit it (their synchronous=NORMAL below
            # still applies per connection, matching the async path).
            _ = conn.execute("PRAGMA journal_mode=WAL")
            _ = conn.execute("""
                CREATE TABLE IF NOT EXISTS coords (
                    file_hash TEXT,
                    page_num INTEGER,
                    coords BLOB,
                    created_at REAL,
                    PRIMARY KEY (file_hash, page_num)
                )
            """)
            _ = conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_created_at ON coords(created_at)"
            )
            # [Wave2] 어노테이션 메모 테이블 — 기존 coords 경로와 무관한 additive 테이블.
            _ = conn.execute(_ANNOTATION_MEMO_DDL)
            _ = conn.execute(_ANNOTATION_MEMO_INDEX_DDL)
            conn.commit()

    def _schema_is_ready(self) -> bool:
        """True when the schema was already created for the current DB path.

        The DB path is module-level config that tests swap per case, so the
        ready flag is keyed to the path it was proven against.
        """
        return self._schema_ready and self._schema_ready_db == str(COORD_CACHE_DB)

    def _mark_schema_ready(self) -> None:
        self._schema_ready = True
        self._schema_ready_db = str(COORD_CACHE_DB)

    def _invalidate_schema_ready(self) -> None:
        """Drop the ready flag so the next ensure recreates the schema.

        External schema loss (dropped tables) otherwise leaves the flag
        stale-True for this DB path and every sync save/read keeps
        failing with "no such table" until restart (round-5 pin).
        """
        self._schema_ready = False
        self._schema_ready_db = None

    def _ensure_schema_sync(self) -> None:
        """Create the schema once per DB path (sync write paths).

        Re-running the DDL on every page save cost a connect plus four
        statements and a commit per call; creation is idempotent, so
        concurrent first callers racing here stay harmless.
        """
        if self._schema_is_ready():
            return
        self._create_schema_sync()
        self._mark_schema_ready()

    def _create_schema_quietly(self, context: str) -> None:
        """``no such table`` recovery shared by the sync read paths."""
        self._invalidate_schema_ready()
        try:
            self._ensure_schema_sync()
        except (OSError, sqlite3.Error) as schema_e:
            logger.debug("%s 스키마 생성 실패: %s", context, schema_e)

    def _sync_write_conn(self) -> sqlite3.Connection:
        """Thread-local persistent connection for the sync write paths.

        Opening and closing a WAL connection per save pays a checkpoint on
        every last-connection close (~12ms measured vs ~0.15ms persistent),
        dwarfing the insert itself. The connection is keyed to the DB path
        so a swapped ``COORD_CACHE_DB`` (tests) reopens instead of writing
        to the old file. Reads stay connect-per-call: they hold no snapshot
        across calls and a fresh connection can never go stale.
        """
        path = str(COORD_CACHE_DB)
        conn = getattr(self._sync_local, "conn", None)
        if conn is not None and getattr(self._sync_local, "path", None) == path:
            return conn
        fresh = sqlite3.connect(path, check_same_thread=False)
        try:
            fresh.execute("PRAGMA journal_mode=WAL")
            fresh.execute("PRAGMA synchronous=NORMAL")
            fresh.execute("PRAGMA busy_timeout=5000")
        except BaseException:
            fresh.close()
            raise
        with self._sync_conns_lock:
            self._sync_conns.add(fresh)
        self._sync_local.conn = fresh
        self._sync_local.path = path
        return fresh

    def _rollback_sync_write(self) -> None:
        """Undo a failed sync insert so the persistent connection stays clean."""
        conn = getattr(self._sync_local, "conn", None)
        if conn is not None:
            with contextlib.suppress(sqlite3.Error):
                conn.rollback()

    def _close_sync_connections(self) -> None:
        """Close every thread-local sync write connection (shutdown path)."""
        with self._sync_conns_lock:
            conns = list(self._sync_conns)
            self._sync_conns.clear()
        for conn in conns:
            with contextlib.suppress(sqlite3.Error):
                conn.close()
        self._sync_local.conn = None
        self._sync_local.path = None

    # -- owner 이벤트 루프 --------------------------------------------------

    def _ensure_owner_loop(self) -> None:
        """전용 owner 이벤트 루프 스레드를 1회 시작합니다."""
        if (
            self._owner_thread is not None
            and self._owner_thread.is_alive()
            and self._owner_loop is not None
            and self._owner_loop.is_running()
        ):
            return

        with self._owner_start_lock:
            if (
                self._owner_thread is not None
                and self._owner_thread.is_alive()
                and self._owner_loop is not None
                and self._owner_loop.is_running()
            ):
                return

            loop = asyncio.new_event_loop()
            self._owner_loop = loop
            ready = threading.Event()

            def _run_loop() -> None:
                asyncio.set_event_loop(loop)
                ready.set()
                loop.run_forever()

            self._owner_thread = threading.Thread(
                target=_run_loop, daemon=True, name="CoordCacheLoop"
            )
            self._owner_thread.start()
            if not ready.wait(timeout=5):
                # 스레드 시작 실패: 필드 리셋 후 명확한 예외 (비실행 루프에
                # run_coroutine_threadsafe를 던지는 사고 방지)
                self._owner_thread = None
                self._owner_loop = None
                raise RuntimeError("좌표 캐시 owner 이벤트 루프 시작 실패")
            logger.info("좌표 캐시 owner 이벤트 루프 시작됨")

    async def _submit(self, coro: Coroutine[Any, Any, Any]) -> Any:
        """코루틴을 owner 루프에서 실행합니다. 호출자가 이미 owner 루프면 직접 실행."""
        self._ensure_owner_loop()
        assert self._owner_loop is not None

        try:
            current_loop = asyncio.get_running_loop()
        except RuntimeError:
            current_loop = None

        if current_loop is self._owner_loop:
            return await coro
        return await asyncio.wrap_future(
            asyncio.run_coroutine_threadsafe(coro, self._owner_loop)
        )

    def _stop_owner_loop(self) -> None:
        """owner 이벤트 루프를 중지하고 스레드를 정리합니다.

        - owner 루프 스레드 자신이 호출하면 join을 생략합니다.
          (자기 스레드 join 시 RuntimeError 발생)
        - _owner_start_lock으로 시작(_ensure_owner_loop)과 직렬화하여
          close() 중 재시작 경합을 방지합니다.
        """
        with self._owner_start_lock:
            loop = self._owner_loop
            thread = self._owner_thread
            if loop is not None and loop.is_running():
                loop.call_soon_threadsafe(loop.stop)
            if thread is not None and threading.current_thread() is not thread:
                thread.join(timeout=5)
            self._owner_thread = None
            self._owner_loop = None
        logger.info("좌표 캐시 owner 루프가 중지되었습니다")

    # -- 내부 구현 (항상 owner 루프에서 실행) --------------------------------

    async def _ensure_schema(self) -> None:
        """첫 DB 접근 시 스키마를 1회 생성하고 eviction 루프를 시작합니다."""
        if self._schema_is_ready():
            return
        await asyncio.to_thread(self._create_schema_sync)
        self._mark_schema_ready()
        if not self._eviction_started:
            self._eviction_started = True
            self._eviction_task = asyncio.create_task(self.start_eviction_loop())
            logger.info("좌표 캐시 eviction 루프 시작됨")

    async def _ensure_worker_started(self) -> None:
        """백그라운드 워커가 시작되지 않았다면 시작합니다 (종료된 워커도 재시작)."""
        if self._worker_task is None or self._worker_task.done():
            self._worker_task = asyncio.create_task(self._write_behind_worker())
            logger.info("좌표 캐시 백그라운드 워커 시작됨")

    def _write_generation_snapshot(self, file_hash: str) -> tuple[int, int]:
        """현재 쓰기 세대 스냅샷 (전역, 파일별). clear가 세대를 올리면 낡은 큐 항목은 무효."""
        return (
            self._global_write_generation,
            self._write_generations.get(file_hash, 0),
        )

    def _bump_write_generation_locked(self, file_hash: str | None) -> None:
        """Advance the write generation shared by every save path (clear path).

        Caller must hold ``_sync_write_lock`` so the bump serializes against a
        sync save's recheck+insert window. Single owner of generation bumps:
        an inline bump in a new clear path could race the sync writers.
        """
        if file_hash:
            self._write_generations[file_hash] = (
                self._write_generations.get(file_hash, 0) + 1
            )
        else:
            self._global_write_generation += 1

    def _reset_write_generations(self) -> None:
        """Reset generation state on close/reuse (single owner)."""
        self._write_generations = {}
        self._global_write_generation = 0

    def _generation_stale(
        self, file_hash: str, generation: tuple[int, int] | None
    ) -> bool:
        """snapshot 이후 clear가 세대를 올렸는지 (sync 저장의 진입+직전 재확인 공용)."""
        return generation is not None and generation != (
            self._write_generation_snapshot(file_hash)
        )

    def _sync_guarded_insert(
        self,
        *,
        file_hash: str,
        page_num: int,
        generation: tuple[int, int] | None,
        log_label: str,
        prepare: Callable[[], tuple[str, tuple[Any, ...]] | None],
    ) -> bool:
        """Run one serialized sync insert guarded by the write generation.

        Single owner of the sync write lock/recheck/insert/rollback sequence
        (``74bafdf``/``b13e57e``/``d4d14c7`` class): a clear bumps the
        generation and deletes under the same lock, so holding it across
        recheck+insert+commit is what closes the resurrection window. Every
        sync save path delegates here instead of duplicating the sequence.
        ``prepare`` returns ``(statement, params)`` or ``None`` when the
        payload is rejected before any DB work.
        """
        if self._generation_stale(file_hash, generation):
            logger.debug(
                "%s 쓰기 세대 불일치로 건너뜀 (clear 이후 항목): %s p%s",
                log_label,
                file_hash,
                page_num,
            )
            return False
        try:
            prepared = prepare()
        except (TypeError, ValueError, OverflowError) as e:
            logger.debug(
                "%s 직렬화 실패 (%s, p%s): %s", log_label, file_hash, page_num, e
            )
            return False
        if prepared is None:
            return False
        statement, params = prepared
        try:
            self._ensure_schema_sync()
        except (OSError, sqlite3.Error) as e:
            logger.debug("%s 스키마 생성 실패: %s", log_label, e)
            return False
        try:
            if not COORD_CACHE_DIR.exists():
                COORD_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            # Recheck + insert under the write lock (round-1/9 pins): the
            # recheck alone leaves a window between check and commit in
            # which a clear (bump+DELETE under the same lock) can land and
            # this insert resurrects the row. Holding the lock across
            # recheck+insert+commit serializes the two writers.
            with self._sync_write_lock:
                if self._generation_stale(file_hash, generation):
                    logger.debug(
                        "%s 쓰기 세대 불일치로 건너뜀 (clear 이후 항목): %s p%s",
                        log_label,
                        file_hash,
                        page_num,
                    )
                    return False
                conn = self._sync_write_conn()
                _ = conn.execute(statement, params)
                conn.commit()
        except (sqlite3.Error, OSError) as e:
            self._rollback_sync_write()
            if isinstance(e, sqlite3.Error) and "no such table" in str(e):
                self._invalidate_schema_ready()
            logger.debug(
                "%s 저장 실패 (%s, p%s): %s", log_label, file_hash, page_num, e
            )
            return False
        return True

    async def _insert_coords_impl(
        self,
        file_hash: str,
        page_num: int,
        coords: list[dict[str, Any]],
        generation: tuple[int, int] | None = None,
    ) -> None:
        """SQLite에 좌표를 기록합니다 (워커와 QueueFull 폴백 공용)."""
        async with self._db_operation() as db:
            if self._generation_stale(file_hash, generation):
                # A clear landed after this write was queued: the row must
                # stay deleted instead of resurrecting from the queue.
                logger.debug(
                    "좌표 쓰기 세대 불일치로 건너뜀 (clear 이후 항목): %s p%s",
                    file_hash,
                    page_num,
                )
                return
            await db.execute(
                "INSERT OR REPLACE INTO coords (file_hash, page_num, coords, created_at) VALUES (?, ?, ?, ?)",
                (file_hash, page_num, orjson.dumps(coords), time.time()),
            )
            await db.commit()

    async def _insert_coords_with_retry(
        self,
        file_hash: str,
        page_num: int,
        coords: list[dict[str, Any]],
        generation: tuple[int, int] | None = None,
    ) -> None:
        """일시적 DB 락/쓰기 오류를 재시도한다 (워커·QueueFull 폴백 공용)."""
        for attempt in range(_WRITE_MAX_ATTEMPTS):
            try:
                await self._insert_coords_impl(
                    file_hash, page_num, coords, generation=generation
                )
                return
            except TypeError as e:
                # Unserializable payload (orjson) is deterministic for this
                # item: drop it without retrying and without killing the
                # worker that would otherwise stop all later saves.
                logger.error(
                    "직렬화 불가 좌표 항목 폐기 (%s, p%s): %s",
                    file_hash,
                    page_num,
                    e,
                )
                return
            except (aiosqlite.Error, OSError, RuntimeError) as e:
                self._conn_healthy = False
                if attempt == _WRITE_MAX_ATTEMPTS - 1:
                    logger.error(
                        "좌표 저장 최종 실패 (%s, p%s): %s", file_hash, page_num, e
                    )
                    return
                await asyncio.sleep(_WRITE_RETRY_BASE_DELAY * (attempt + 1))

    async def _write_behind_worker(self) -> None:
        """백그라운드에서 큐의 좌표 데이터를 SQLite에 저장합니다."""
        while True:
            try:
                item = await self._queue.get()
                file_hash, page_num, coords = item[0], item[1], item[2]
                # 4번째 원소는 enqueue 시점 세대 스냅샷. 레거시 3-튜플 항목은
                # 세대 검사 없이 기록한다 (수동 큐 주입 테스트와의 호환).
                generation = item[3] if len(item) > 3 else None
                try:
                    await self._insert_coords_with_retry(
                        file_hash, page_num, coords, generation=generation
                    )
                except asyncio.CancelledError:
                    raise
                except Exception:
                    # One bad item must never kill the worker: later saves
                    # would queue forever behind a dead task.
                    logger.error(
                        "좌표 쓰기 항목 처리 실패 (%s, p%s) — 항목만 폐기",
                        file_hash,
                        page_num,
                        exc_info=True,
                    )
                finally:
                    self._queue.task_done()
            except asyncio.CancelledError:
                break
            except (aiosqlite.Error, OSError) as e:
                logger.error(f"워커 루프 오류: {e}")

    async def _get_connection(self) -> aiosqlite.Connection:
        """재사용 가능한 단일 연결을 반환합니다. 지연 검증 + 상태 추적로 SELECT 1 핑을 제거합니다."""
        await self._ensure_schema()
        now = time.monotonic()
        async with self._conn_lock:
            # 0. DB 경로가 바뀌면 기존 연결은 이전 DB를 가리킨다 — 닫고 재연결
            # (round-6 interrogate pin; sync 경로는 경로 키로 이미 재연결한다).
            if (
                self._conn is not None
                and self._conn_db_path is not None
                and self._conn_db_path != str(COORD_CACHE_DB)
            ):
                logger.debug("DB 경로 변경 감지, 연결 재수립")
                with contextlib.suppress(Exception):
                    await self._conn.close()
                self._conn = None
                self._conn_db_path = None
                self._conn_healthy = False
                return await self._connect()
            # 1. 기존 연결이 있고, 생존 시간 내이며, 최근 헬스체크 통과 시 즉시 반환
            if (
                self._conn is not None
                and self._conn_healthy
                and (now - self._conn_created_at) < _CONNECTION_MAX_AGE
                and (now - self._last_health_check) < _CONNECTION_HEALTH_CHECK_INTERVAL
            ):
                return self._conn

            # 2. [R1b-09] 연결 수명(_CONNECTION_MAX_AGE) 초과 → 헬스체크 주기와
            #    무관하게 즉시 재연결 (DB 파일 외부 교체/삭제 감지 지연 제거)
            if (
                self._conn is not None
                and (now - self._conn_created_at) >= _CONNECTION_MAX_AGE
            ):
                logger.debug(
                    f"연결 수명 경과 ({(now - self._conn_created_at):.0f}s), 재연결"
                )
                with contextlib.suppress(Exception):
                    await self._conn.close()
                self._conn = None
                self._conn_healthy = False
                return await self._connect()

            # 3. 수명 내이지만 health 플래그가 False이거나 헬스체크 주기 도래 →
            #    지연 검증 (SELECT 1). 플래그가 False인데 4번으로 흐르면 쓰기
            #    실패 이후 깨진 연결을 주기 동안 그대로 반환하게 된다.
            if self._conn is not None:
                if (not self._conn_healthy) or (
                    (now - self._last_health_check) >= _CONNECTION_HEALTH_CHECK_INTERVAL
                ):
                    try:
                        await self._conn.execute("SELECT 1")
                        self._conn_healthy = True
                        self._last_health_check = now
                        return self._conn
                    except Exception:
                        logger.debug("연결 헬스체크 실패, 재연결 시도")
                        with contextlib.suppress(Exception):
                            await self._conn.close()
                        self._conn = None
                        self._conn_healthy = False
                        return await self._connect()
                # 4. 수명·헬스체크 모두 유효 → 이전 상태 신뢰하고 반환 (낙관적)
                return self._conn

            # 5. 연결이 없거나 재연결 후 → 신규 생성 + WAL 모드
            return await self._connect()

    async def _connect(self) -> aiosqlite.Connection:
        """새 SQLite 연결을 생성하고 WAL 모드로 초기화합니다. (owner 루프 전용)"""
        try:
            conn = aiosqlite.connect(COORD_CACHE_DB)
            # aiosqlite's worker is non-daemon by default. A connection left open
            # at process exit blocks threading._shutdown before atexit cleanup
            # (src/main.py::_cleanup_coord_cache) can close it, so the pytest
            # process hangs after printing its final summary. Daemonize the
            # worker before `await conn` starts it; close() still drains it.
            conn._thread.daemon = True
            await conn
            await conn.execute("PRAGMA journal_mode=WAL")
            await conn.execute("PRAGMA synchronous=NORMAL")
            await conn.execute("PRAGMA cache_size=-32768")  # 32MB 캐시
        except (aiosqlite.Error, OSError) as e:
            # [R1b-09] 재연결 실패를 명시적 예외로 표면화 (낙관적 반환 제거)
            raise RuntimeError(f"좌표 캐시 DB 연결 실패: {COORD_CACHE_DB} — {e}") from e
        self._conn = conn
        self._conn_db_path = str(COORD_CACHE_DB)
        self._conn_created_at = time.monotonic()
        self._last_health_check = time.monotonic()
        self._conn_healthy = True
        return conn

    @contextlib.asynccontextmanager
    async def _db_operation(self) -> AsyncIterator[aiosqlite.Connection]:
        """Serialize SQLite work on the single shared connection.

        A cancelled owner-loop coroutine must not leave an open transaction
        behind: the next writer on that connection would commit both payloads.
        Connection lookup stays inside the lock so a contender cannot close
        the connection an active operation is still using.
        """
        async with self._db_lock:
            db = await self._get_connection()
            try:
                yield db
            except BaseException:
                with contextlib.suppress(Exception):
                    await asyncio.shield(db.rollback())
                raise

    async def start_eviction_loop(self) -> None:
        """백그라운드에서 주기적으로 캐시를 정리합니다."""
        while True:
            await asyncio.sleep(_EVICTION_INTERVAL_SECONDS)
            try:
                await self._evict_old_entries()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"백그라운드 캐시 정리 중 오류: {e}")

    async def _evict_old_entries(self) -> None:
        """TTL 및 크기 제한에 따라 오래된 캐시 파일을 정리합니다."""
        async with self._db_operation() as db:
            # 1. TTL 만료 삭제
            ttl_seconds = CACHE_TTL_DAYS * 86400
            now = time.time()
            _ = await db.execute(
                "DELETE FROM coords WHERE ? - created_at > ?", (now, ttl_seconds)
            )
            # [Wave2] 메모 행도 동일 TTL로 만료 (coords 크기 계산은 기존식 유지).
            await db.execute(_ANNOTATION_MEMO_DDL)
            _ = await db.execute(
                "DELETE FROM annotation_memo WHERE ? - created_at > ?",
                (now, ttl_seconds),
            )

            # 2. 크기 제한 — [R1b-07] SUM(length(coords)) 기반 초과 감지 후 배치 삭제.
            #    상한을 초과하면 오래된 행부터 반복 삭제해 한 사이클에서 상한 이하로
            #    되돌립니다. (기존 LIMIT 10은 10행/30분 = 하루 480행에 불과해
            #    500MB 상한이 사실상 비작동이었습니다)
            #
            #    [오버 삭제 방지] 삭제 후보를 "created_at 오름차순 누적 바이트가
            #    현재 초과분 이하"인 행으로 한정해, 한 번의 배치가 보존해야 할
            #    최신 행까지 휩쓸지 않도록 합니다. 행 수는 _EVICTION_BATCH_SIZE로
            #    상한을 둡니다(사이클당 작업량 바운드).
            size_limit = MAX_CACHE_SIZE_MB * 1024 * 1024
            while True:
                async with db.execute(
                    "SELECT COALESCE(SUM(length(coords)), 0) FROM coords"
                ) as cursor:
                    row = await cursor.fetchone()
                total_size = row[0] if row else 0
                if total_size <= size_limit:
                    break
                excess = total_size - size_limit
                cur = await db.execute(
                    "DELETE FROM coords WHERE rowid IN ("
                    "SELECT rowid FROM ("
                    "  SELECT rowid,"
                    "    SUM(length(coords)) OVER ("
                    "      ORDER BY created_at ASC, rowid ASC"
                    "    ) AS cum_size"
                    "  FROM coords"
                    ") WHERE cum_size <= ?"
                    " ORDER BY rowid LIMIT ?)",
                    (excess, _EVICTION_BATCH_SIZE),
                )
                if not cur.rowcount:
                    # 누적 바이트가 초과분을 넘는 단일 행만 남은 경우(너무 큰 1행),
                    # 가장 오래된 1행을 삭제해 진행을 보장합니다. 최신 행은 모든
                    # 오래된 행이 사라지고도 상한을 넘을 때만 삭제 대상이 됩니다.
                    cur = await db.execute(
                        "DELETE FROM coords WHERE rowid = ("
                        "SELECT rowid FROM coords"
                        " ORDER BY created_at ASC, rowid ASC LIMIT 1"
                        ")"
                    )
                    if not cur.rowcount:
                        # 안전망: 삭제할 행이 없는데도 상한 미달이 아닌 경우 루프 종료
                        break
            await db.commit()

    # -- 공개 API (루프 독립) ----------------------------------------------

    async def save_coords(
        self,
        file_hash: str,
        page_num: int,
        coords: list[Any],
    ) -> bool:
        """좌표 데이터를 캐시에 저장합니다 (Write-Behind)."""
        if not file_hash or not coords:
            return False

        # [R2-09] 저장 전 5-tuple 정규화 — pymupdf4llm 8-tuple과 C-엔진 5-tuple을 통일.
        # 하이드레이션 읽기 경로(utils.py: c[0..4] 소비)와 대칭을 유지합니다.
        normalized = [to_coord5(w) for w in coords]

        try:
            await self._submit(self._save_coords_impl(file_hash, page_num, normalized))
            return True
        except Exception as e:
            logger.error(f"좌표 캐시 큐 삽입 실패 ({file_hash}, p{page_num}): {e}")
            return False

    async def _save_coords_impl(
        self,
        file_hash: str,
        page_num: int,
        coords: list[dict[str, Any]],
    ) -> None:
        await self._ensure_worker_started()
        generation = self._write_generation_snapshot(file_hash)
        try:
            # 큐가 가득 차면 블로킹하지 않고 즉시 SQLite 기록으로 폴백.
            # 좌표는 제품 차별화 기능(하이라이트)의 근간이므로 조용한 드롭은 금지.
            self._queue.put_nowait((file_hash, page_num, coords, generation))
        except asyncio.QueueFull:
            logger.info(
                f"좌표 캐시 큐 가득 참 — 즉시 기록 폴백 ({file_hash}, p{page_num})"
            )
            await self._submit(
                self._insert_coords_with_retry(
                    file_hash, page_num, coords, generation=generation
                )
            )

    async def get_coords_batch(
        self, file_hash: str, page_nums: list[int]
    ) -> dict[int, list[dict[str, Any]]]:
        """캐시에서 여러 페이지의 좌표 데이터를 한 번에 로드합니다."""
        if not page_nums:
            return {}

        try:
            return await self._submit(self._get_coords_batch_impl(file_hash, page_nums))
        except Exception as e:
            logger.error(f"좌표 캐시 배치 로드 실패 ({file_hash}): {e}")
            raise CoordCacheReadError(
                f"좌표 캐시 배치 로드 실패 ({file_hash})",
                details={"file_hash": file_hash, "cause": str(e)},
            ) from e

    async def _get_coords_batch_impl(
        self, file_hash: str, page_nums: list[int]
    ) -> dict[int, list[dict[str, Any]]]:
        try:
            # IN 절을 위한 쿼리 생성
            placeholders = ",".join(["?"] * len(page_nums))
            # Placeholder count is derived from len(page_nums); page_nums are ints and
            # file_hash is bound as a parameter, so no user input reaches the SQL text.
            query = _COORD_BATCH_SELECT_SQL.format(placeholders=placeholders)

            results = {}
            async with (
                self._db_operation() as db,
                db.execute(query, (file_hash, *page_nums, _ttl_cutoff())) as cursor,
            ):
                async for row in cursor:
                    payload = orjson.loads(row[1])
                    # Same payload-type contract as the sync path: a
                    # corrupt non-list payload is a miss, not a value.
                    if isinstance(payload, list):
                        results[row[0]] = payload
            return results
        except Exception as e:
            logger.error(f"좌표 캐시 배치 로드 실패 ({file_hash}): {e}")
            self._conn_healthy = False
            # 읽기 실패를 빈 결과({}=캐시 미스)로 위장하지 않는다. 외층
            # get_coords_batch가 CoordCacheReadError로 변환해 호출자
            # (document_hydrator)가 per-file 실패 마커를 기록하게 한다.
            raise

    async def get_coords(
        self, file_hash: str, page_num: int
    ) -> list[dict[str, Any]] | None:
        """캐시에서 좌표 데이터를 로드합니다."""
        try:
            return await self._submit(self._get_coords_impl(file_hash, page_num))
        except Exception as e:
            logger.error(f"좌표 캐시 로드 실패 ({file_hash}, p{page_num}): {e}")
            raise CoordCacheReadError(
                f"좌표 캐시 로드 실패 ({file_hash}, p{page_num})",
                details={
                    "file_hash": file_hash,
                    "page_num": page_num,
                    "cause": str(e),
                },
            ) from e

    async def _get_coords_impl(
        self, file_hash: str, page_num: int
    ) -> list[dict[str, Any]] | None:
        try:
            async with (
                self._db_operation() as db,
                db.execute(
                    _COORD_SELECT_SQL,
                    (file_hash, page_num, _ttl_cutoff()),
                ) as cursor,
            ):
                row = await cursor.fetchone()
                if row:
                    payload = orjson.loads(row[0])
                    return payload if isinstance(payload, list) else None
            return None
        except Exception as e:
            logger.error(f"좌표 캐시 로드 실패 ({file_hash}, p{page_num}): {e}")
            self._conn_healthy = False
            # 배치 경로와 동일: 실패를 None(=미스)으로 위장하지 않고
            # 외층 get_coords가 CoordCacheReadError로 변환하도록 재발생.
            raise

    def get_coords_sync(self, file_hash: str, page_num: int) -> list[Any] | None:
        """캐시에서 좌표 단건을 동기로 조회합니다 (이벤트 루프 불요, never raise)."""
        if not file_hash:
            return None
        try:
            if not COORD_CACHE_DIR.exists():
                COORD_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            with sqlite3.connect(COORD_CACHE_DB) as conn:
                cursor = conn.execute(
                    _COORD_SELECT_SQL,
                    (file_hash, page_num, _ttl_cutoff()),
                )
                row = cursor.fetchone()
        except sqlite3.OperationalError as e:
            if "no such table" in str(e):
                self._create_schema_quietly("좌표 캐시")
            else:
                logger.debug(f"좌표 캐시 조회 실패 ({file_hash}, p{page_num}): {e}")
            return None
        except (sqlite3.Error, OSError) as e:
            logger.debug(f"좌표 캐시 조회 실패 ({file_hash}, p{page_num}): {e}")
            return None
        if row is None:
            return None
        try:
            payload = orjson.loads(row[0])
        except (ValueError, TypeError) as e:
            logger.debug(f"좌표 캐시 역직렬화 실패 ({file_hash}, p{page_num}): {e}")
            return None
        if isinstance(payload, list):
            return payload
        return None

    def save_coords_sync(
        self,
        file_hash: str,
        page_num: int,
        coords: list[Any],
        generation: tuple[int, int] | None = None,
    ) -> bool:
        """좌표 데이터를 캐시에 동기로 저장합니다 (이벤트 루프 불요, 즉시 반영).

        ``generation`` is a snapshot from ``_write_generation_snapshot``
        taken before the caller's extraction loop: a clear that lands
        mid-extraction must not be undone by the loop's late saves
        resurrecting the deleted rows (the async queue path guards the
        same way at insert time).
        """
        if not file_hash or not coords:
            return False

        def _prepare() -> tuple[str, tuple[Any, ...]] | None:
            normalized = [to_coord5(w) for w in coords]
            blob = orjson.dumps(normalized)
            return (
                "INSERT OR REPLACE INTO coords "
                "(file_hash, page_num, coords, created_at) VALUES (?, ?, ?, ?)",
                (file_hash, page_num, blob, time.time()),
            )

        return self._sync_guarded_insert(
            file_hash=file_hash,
            page_num=page_num,
            generation=generation,
            log_label="좌표 캐시",
            prepare=_prepare,
        )

    def get_annotation_memo_sync(
        self, file_hash: str, page_num: int, normtext_hash: str
    ) -> list[dict[str, Any]] | None:
        """어노테이션 메모 단건 조회 (동기, 이벤트 루프 불요).

        PK 단건 조회라 O(1)이며 fitz를 열지 않습니다. 미스·저장소 실패 시
        ``None`` 을 반환하고 절대 raise하지 않습니다 (호출자는 fitz 경로로 폴백).
        """
        if not file_hash or not normtext_hash:
            return None
        try:
            if not COORD_CACHE_DIR.exists():
                COORD_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            with sqlite3.connect(COORD_CACHE_DB) as conn:
                cursor = conn.execute(
                    _MEMO_SELECT_SQL,
                    (file_hash, page_num, normtext_hash, _ttl_cutoff()),
                )
                row = cursor.fetchone()
        except sqlite3.OperationalError as e:
            if "no such table" in str(e):
                self._create_schema_quietly("메모")
            else:
                logger.debug(f"메모 조회 실패 ({file_hash}, p{page_num}): {e}")
            return None
        except (sqlite3.Error, OSError) as e:
            logger.debug(f"메모 조회 실패 ({file_hash}, p{page_num}): {e}")
            return None
        if row is None:
            return None
        try:
            payload = orjson.loads(row[0])
        except (ValueError, TypeError) as e:
            logger.debug(f"메모 역직렬화 실패 ({file_hash}, p{page_num}): {e}")
            return None
        if not isinstance(payload, list):
            return None
        valid = _valid_annotation_boxes(payload, page_num)
        # A wholly corrupt row is a miss, not a confirmed-empty hit: the
        # caller falls back to a fresh search instead of trusting it.
        if valid is None or (payload and not valid):
            return None
        return valid

    def save_annotation_memo_sync(
        self,
        file_hash: str,
        page_num: int,
        normtext_hash: str,
        annotations: list[dict[str, Any]],
        generation: tuple[int, int] | None = None,
    ) -> bool:
        """확정 라인박스 어노테이션을 메모에 저장합니다 (동기, never raise).

        ``generation`` mirrors ``save_coords_sync``: a stale snapshot
        (clear landed after it was taken) skips the write instead of
        resurrecting the deleted memo rows.
        """
        if not file_hash or not normtext_hash:
            return False

        def _prepare() -> tuple[str, tuple[Any, ...]] | None:
            valid = _valid_annotation_boxes(annotations, page_num)
            if valid is None or (annotations and not valid):
                return None
            blob = orjson.dumps(valid)
            return (
                "INSERT OR REPLACE INTO annotation_memo "
                "(file_hash, page_num, normtext_hash, annotations, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (file_hash, page_num, normtext_hash, blob, time.time()),
            )

        return self._sync_guarded_insert(
            file_hash=file_hash,
            page_num=page_num,
            generation=generation,
            log_label="메모",
            prepare=_prepare,
        )

    async def get_annotation_memo(
        self, file_hash: str, page_num: int, normtext_hash: str
    ) -> list[dict[str, Any]] | None:
        """어노테이션 메모 조회 (비동기, Task3 prefetch 경로용)."""
        if not file_hash or not normtext_hash:
            return None
        try:
            return await self._submit(
                self._get_annotation_memo_impl(file_hash, page_num, normtext_hash)
            )
        except (OSError, ValueError, TypeError, RuntimeError) as e:
            logger.debug(f"메모 조회 실패 ({file_hash}, p{page_num}): {e}")
            return None

    async def _get_annotation_memo_impl(
        self, file_hash: str, page_num: int, normtext_hash: str
    ) -> list[dict[str, Any]] | None:
        try:
            async with self._db_operation() as db:
                await db.execute(_ANNOTATION_MEMO_DDL)
                async with db.execute(
                    _MEMO_SELECT_SQL,
                    (file_hash, page_num, normtext_hash, _ttl_cutoff()),
                ) as cursor:
                    row = await cursor.fetchone()
                    if row:
                        payload = orjson.loads(row[0])
                        if isinstance(payload, list):
                            valid = _valid_annotation_boxes(payload, page_num)
                            if valid is None or (payload and not valid):
                                return None
                            return valid
            return None
        except (aiosqlite.Error, OSError, ValueError, TypeError) as e:
            logger.debug(f"메모 조회 실패 ({file_hash}, p{page_num}): {e}")
            self._conn_healthy = False
            return None

    async def save_annotation_memo(
        self,
        file_hash: str,
        page_num: int,
        normtext_hash: str,
        annotations: list[dict[str, Any]],
    ) -> bool:
        """어노테이션 메모 저장 (비동기, Task3 prefetch 경로용)."""
        if not file_hash or not normtext_hash:
            return False
        # Snapshot the write generation at submit time (round-2 interrogate
        # pin): the impl rechecks it at insert time so a clear landing
        # between submit and insert cannot be undone by this save — the
        # same guard the coords async path and the sync memo path carry.
        generation = self._write_generation_snapshot(file_hash)
        try:
            await self._submit(
                self._save_annotation_memo_impl(
                    file_hash,
                    page_num,
                    normtext_hash,
                    annotations,
                    generation=generation,
                )
            )
            return True
        except (OSError, ValueError, TypeError, RuntimeError) as e:
            logger.debug(f"메모 저장 실패 ({file_hash}, p{page_num}): {e}")
            return False

    async def _save_annotation_memo_impl(
        self,
        file_hash: str,
        page_num: int,
        normtext_hash: str,
        annotations: list[dict[str, Any]],
        generation: tuple[int, int] | None = None,
    ) -> None:
        valid = _valid_annotation_boxes(annotations, page_num)
        if valid is None or (annotations and not valid):
            return
        try:
            blob = orjson.dumps(valid)
        except (TypeError, ValueError, OverflowError) as e:
            logger.debug(f"메모 직렬화 실패 ({file_hash}, p{page_num}): {e}")
            return
        try:
            async with self._db_operation() as db:
                if self._generation_stale(file_hash, generation):
                    logger.debug(
                        "메모 쓰기 세대 불일치로 건너뜀 (clear 이후 항목): %s p%s",
                        file_hash,
                        page_num,
                    )
                    return
                await db.execute(_ANNOTATION_MEMO_DDL)
                await db.execute(
                    "INSERT OR REPLACE INTO annotation_memo "
                    "(file_hash, page_num, normtext_hash, annotations, created_at) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (file_hash, page_num, normtext_hash, blob, time.time()),
                )
                await db.commit()
        except (aiosqlite.Error, OSError) as e:
            logger.debug(f"메모 저장 실패 ({file_hash}, p{page_num}): {e}")
            self._conn_healthy = False

    async def clear_cache(self, file_hash: str | None = None):
        """특정 파일 또는 전체 캐시를 삭제합니다 (비동기)."""
        await self._submit(self._clear_cache_impl(file_hash))

    async def _clear_cache_impl(self, file_hash: str | None = None):
        # Bump + DELETE under the sync-write lock (round-9 interrogate
        # pin): sync saves hold the same lock across recheck+insert, so a
        # clear can never interleave between a sync save's generation
        # recheck and its commit (the residual TOCTOU window).
        with self._sync_write_lock:
            # Bump the write generation BEFORE the awaited DELETE: queued or
            # in-flight writes carrying the old snapshot are skipped at insert
            # time, so they cannot resurrect rows after the clear commits.
            self._bump_write_generation_locked(file_hash)
            try:
                async with self._db_operation() as db:
                    await db.execute(_ANNOTATION_MEMO_DDL)
                    if file_hash:
                        await db.execute(
                            "DELETE FROM coords WHERE file_hash = ?", (file_hash,)
                        )
                        await db.execute(
                            "DELETE FROM annotation_memo WHERE file_hash = ?",
                            (file_hash,),
                        )
                    else:
                        await db.execute("DELETE FROM coords")
                        await db.execute("DELETE FROM annotation_memo")
                    await db.commit()
            except aiosqlite.Error as e:
                logger.error(f"좌표 캐시 삭제 중 오류: {e}")

    async def close(self) -> None:
        """연결 및 백그라운드 태스크를 정리하고 owner 루프를 종료합니다.

        종료 후 재사용(테스트)을 위해 루프에 바인딩된 프리미티브도
        초기화합니다. (이전 루프에 묶인 _conn_lock/_queue는 다음 루프에서
        "different event loop" 오류를 유발합니다)
        """
        self._close_sync_connections()
        if self._owner_loop is None:
            return
        await self._submit(self._close_impl())
        self._stop_owner_loop()
        self._conn_lock = asyncio.Lock()
        self._db_lock = asyncio.Lock()
        self._queue = asyncio.Queue(maxsize=_WRITE_BEHIND_QUEUE_MAX)
        self._reset_write_generations()
        # [R1b-05] close→재사용 시 가드를 리셋하지 않으면 _ensure_schema가 조기
        # 반환해 eviction 루프가 영구 비활성됩니다 (worker는 _ensure_worker_started가
        # _worker_task is None으로 재시작하지만 eviction은 재시작되지 않았음).
        self._schema_ready = False
        self._schema_ready_db = None
        self._eviction_started = False

    async def _close_impl(self) -> None:
        # Write-behind 큐 드레인: 워커가 살아있는 동안 join으로 잔여분 처리를
        # 대기한다. 타임아웃 시 경고를 남기고 동기 폴백으로 마저 기록한다.
        worker = self._worker_task
        if worker is not None and not worker.done() and not self._queue.empty():
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self._queue.join(), timeout=30)

        for task in (self._worker_task, self._eviction_task):
            if task is not None and not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
        self._worker_task = None
        self._eviction_task = None

        # 워커 종료 후에도 큐에 잔여분이 있으면(타임아웃/크래시) 직접 기록한다.
        leftovers: list[tuple[Any, ...]] = []
        while not self._queue.empty():
            try:
                leftovers.append(self._queue.get_nowait())
            except asyncio.QueueEmpty:
                break
        for item in leftovers:
            file_hash, page_num, coords = item[0], item[1], item[2]
            generation = item[3] if len(item) > 3 else None
            try:
                await self._insert_coords_impl(
                    file_hash, page_num, coords, generation=generation
                )
            except (aiosqlite.Error, OSError, RuntimeError, TypeError) as e:
                logger.error(
                    f"종료 시 잔여 좌표 기록 실패 ({file_hash}, p{page_num}): {e}"
                )
            finally:
                self._queue.task_done()

        async with self._conn_lock:
            if self._conn is not None:
                with contextlib.suppress(Exception):
                    await self._conn.close()
                self._conn = None
                self._conn_db_path = None
                self._conn_healthy = False


# 싱글톤 인스턴스 노출
coord_cache = CoordCacheManager()
