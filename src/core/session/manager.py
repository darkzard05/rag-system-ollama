"""
Session Management (Reliable Sync)

UI 스레드와 비동기 스레드 간의 완벽한 데이터 공유를 위해
전역 폴백 저장소를 주 데이터원으로 사용합니다.

Concurrency contract
--------------------
The store is a single global dict-of-dicts (`_fallback_sessions`) guarded by
two locks with a strict ownership split:

- `_map_lock` (a single shared `threading.Lock`) protects ONLY the container
  structure of `_fallback_sessions` and `_session_locks`: creating a session's
  state lazily (`_get_state`), creating a per-session lock lazily
  (`_acquire_lock`), session eviction (`_evict_oldest_session_locked`), and the
  bulk teardown (`reset`). It never guards the *contents* of an individual
  session's state dict.

- Each session owns a dedicated `threading.Lock` (created lazily in
  `_acquire_lock` and stored in `_session_locks`). EVERY read-modify-write on a
  session's state takes this per-session lock for the ENTIRE operation:
  `set`, `get` (when `create=True`, and the non-creating read path),
  `add_message`, `add_status_log`, `reset_conversation`, `delete`,
  `delete_session`, and the
  dirty-key snapshot in
  `sync_to_streamlit`. The per-session lock is always acquired BEFORE
  `_map_lock` (via `_get_state`), so the lock ordering is consistent and
  deadlock-free.

Read/write ownership:
- Writes to a session's state dict (and its nested mutable lists `messages`,
  `status_logs`, `doc_pool`, `_dirty_keys`) happen ONLY while holding that
  session's per-session lock. The lists are mutated in place; callers must not
  retain and mutate a reference across lock boundaries.
- Reads of a single key are atomic because `get` holds the per-session lock for
  the whole read. Cross-session reads never touch another session's lock.

Cross-thread safety (RAGSystem async + UI): because every access to a given
session is serialized by that session's per-session lock regardless of which
thread/async task performs it, the same `session_id` accessed concurrently from
the `RAGSystem` worker and the Streamlit/UI thread cannot corrupt state or
observe a torn update. The UI mirror (`sync_to_streamlit`) snapshots
`_dirty_keys` and deep-copies the values while holding the per-session lock, so
the partial-read / shared-alias / TOCTOU problems are excluded by
construction. The optional `_ui_sync` adapter is only invoked AFTER the lock is
released, so the UI layer never participates in the locked critical section.
"""

from __future__ import annotations

import contextlib
import copy
import logging
import os
import threading
import time
import uuid
from collections.abc import MutableSet, Set
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any

from common.constants import MAX_MESSAGE_HISTORY
from common.resilience import retry_with_backoff
from core.build_state import (
    BuildEvent,
    BuildPhase,
    BuildState,
    apply_event,
    initial_build_state,
    is_terminal,
)

if TYPE_CHECKING:
    # Type-only import: never executed at runtime, so core stays free of any
    # streamlit import. SessionManager.set_ui_sync accepts the UI-sync adapter
    # protocol implemented by ui.session_sync.StreamlitSessionSync.
    from ui.session_sync import StreamlitSessionSync

logger = logging.getLogger(__name__)
_session_id_var: ContextVar[str] = ContextVar("session_id", default="default")
# 활성 세션 상한: 무분별한 세션 생성(예: API 헤더 남용)으로 인한 무한 성장 방지
MAX_ACTIVE_SESSIONS = 64
# 빌드 위상 순위 (BuildPhase 선언 순서). set() 경로의 단조성 검사에서
# 늦은/삐뚤어진 스냅샷이 진행 중인 빌드를 되돌리지 못하게 한다.
_PHASE_RANK = {phase: rank for rank, phase in enumerate(BuildPhase)}


class SessionManager:
    """
    모든 데이터를 전역 딕셔너리에 저장하여 스레드 간 격리를 해제하고 동기화를 보장합니다.
    """

    DEFAULT_SESSION_STATE: dict[str, Any] = {
        "messages": [],
        "doc_pool": {},
        "last_selected_model": None,
        "last_uploaded_file_name": None,
        "last_selected_embedding_model": None,
        "pdf_processed": False,
        "pdf_processing_error": None,
        "pdf_file_path": None,
        "file_hash": None,
        "rag_engine": None,
        "rag_engine_file_hash": None,
        "llm": None,
        "embedder": None,
        "is_generating_answer": False,
        "streaming_buffer": "",
        "streaming_thought": "",
        "global_status": "문서 업로드 대기 중",
        "status_level": "success",
        "global_progress": 0,
        "is_first_run": True,
        "needs_rag_rebuild": False,
        "needs_qa_chain_update": False,
        "new_file_uploaded": False,
        "rebuild_error": None,
        "is_building_rag": False,
        "rebuild_cancelled": False,
        "build_state": None,
        "rag_build_complete_flag": False,
        "status_logs": [],
        "current_page": 1,
    }

    # UI 렌더링에 전혀 필요 없는 무거운 백엔드 런타임 객체 키.
    # 여기 등록된 키는 SSoT(``_fallback_sessions``)에만 보관하고 UI 미러
    # (``st.session_state``)로는 값을 복사하지 않는다. 그렇지 않으면 FAISS
    # docstore/index, BM25 역색인, LangGraph 컴파일 그래프, LLM/임베더
    # 클라이언트가 Streamlit 세션마다 복제되어 세션당 수백 MB가 팽창한다.
    # 소비(참조)는 항상 ``SessionManager.get`` 또는 ResourceCoordinator를
    # 통해 SSoT에서 수행해야 한다.
    _NON_UI_SYNC_KEYS: frozenset[str] = frozenset(
        {
            "active_faiss_retriever",
            "active_bm25_retriever",
            "rag_engine",
            "llm",
            "embedder",
            "doc_pool",
            # Large 1-page preview bytes are read from the SSoT on demand by
            # viewer.py; mirroring them into st.session_state doubles memory.
            "first_page_preview",
            # Internal upload hand-off (callback -> viewer/worker). Holds the
            # pending PDF bytes until the background flush writes them.
            "pending_upload_persist",
            "_cleared_build_token",
            "_pipeline_build_owner",
        }
    )

    _fallback_sessions: dict[str, dict[str, Any]] = {}
    _session_locks: dict[str, threading.Lock] = {}
    # Per-session generation counters, deliberately kept outside the
    # session state dict: reset_all_state deletes and recreates the state
    # under the same session id, and late background workers must still be
    # able to tell that the session they started in is gone.
    _session_generations: dict[str, int] = {}
    # Cleared build tokens kept OUTSIDE the state dict (round-9 pin):
    # reset_all_state recreates state under the same sid, and the
    # in-state tombstone would be lost with it, resurrecting stale builds.
    _cleared_build_tokens: dict[str, str] = {}
    # In-flight generation turn refcounts (round-12 pin): concurrent turns
    # in one session must not clear is_generating_answer while another
    # turn is still running.
    _active_turn_counts: dict[str, int] = {}
    # Sids with an in-flight delete_session (round-11 pin): generic set()
    # writers arriving in the delete window must not resurrect the session.
    _deleting_sessions: set[str] = set()
    # Tombstones for terminally deleted sessions (round-15 pin): after
    # delete_session() completes, _deleting_sessions is cleared, so a late
    # set()/add_message() would otherwise re-create the session via
    # _get_state(). This persistent tombstone blocks that resurrection until
    # the sid is explicitly re-initialized.
    _deleted_session_tombstones: set[str] = set()
    _map_lock = threading.Lock()

    # 생성 중인 세션을 퇴출 대상에서 제외할 최대 시간(초).
    # 합법적인 생성/스트리밍은 이보다 짧으므로, 이 시간보다 오래 last_accessed가
    # 갱신되지 않은 채 is_generating_answer가 True인 세션은 끊긴(tab close/재시작)
    # 세션으로 간주하고 퇴출합니다.
    MAX_GENERATION_SECONDS = (
        1800  # 30 min; > any legit generation so live streams survive
    )

    # Pluggable UI-sync adapter. When installed (via set_ui_sync), session state
    # is mirrored into the live UI (e.g. Streamlit) without core importing any
    # UI framework. None means "no UI layer attached" -> core uses only the
    # global store. Tuned to the Adapter protocol: write(key, val) / read(key, default).
    _ui_sync: StreamlitSessionSync | None = None

    @classmethod
    def set_ui_sync(cls, adapter: StreamlitSessionSync | None) -> None:
        """Attach (or detach with None) the UI-sync adapter for this session layer."""
        cls._ui_sync = adapter

    @classmethod
    def reset(cls) -> None:
        with cls._map_lock:
            cls._fallback_sessions.clear()
            cls._session_locks.clear()
            cls._session_generations.clear()
            cls._cleared_build_tokens.clear()
            cls._active_turn_counts.clear()
        # Detach any UI-sync adapter installed via set_ui_sync (e.g. by main.py
        # at import time). Leaving it attached makes `get()` prefer the live UI
        # store over the global fallback, which breaks test isolation and any
        # non-UI consumer that expects the fallback store to be authoritative.
        cls.set_ui_sync(None)
        cls._remember_context_sid("default")

    @classmethod
    def get_session_generation(cls, session_id: str | None = None) -> int:
        """Current lifecycle generation for a session (0 if never reset)."""
        sid = cls._resolve_sid(session_id)
        with cls._map_lock:
            return cls._session_generations.get(sid, 0)

    @classmethod
    def _bump_session_generation_locked(cls, sid: str) -> int:
        """Advance the generation (caller must hold ``_map_lock``)."""
        sid = cls._canonical_sid(sid)
        generation = cls._session_generations.get(sid, 0) + 1
        cls._session_generations[sid] = generation
        if len(cls._session_generations) > MAX_ACTIVE_SESSIONS * 4:
            for stale_sid in list(cls._session_generations):
                if stale_sid != sid and stale_sid not in cls._fallback_sessions:
                    del cls._session_generations[stale_sid]
        return generation

    @classmethod
    def _bump_session_generation(cls, sid: str) -> int:
        """Advance the session generation, invalidating in-flight workers."""
        with cls._map_lock:
            return cls._bump_session_generation_locked(sid)

    @classmethod
    def _is_streamlit_running(cls) -> bool:
        """Streamlit 런타임이 현재 스레드/프로세스에서 실행 중인지 확인합니다."""
        try:
            from streamlit.runtime import exists

            return exists()
        except ImportError:
            return False

    @classmethod
    def _acquire_lock(cls, session_id: str | None = None) -> threading.Lock:
        """세션별 전용 락을 반환합니다."""
        sid = cls._resolve_sid(session_id)
        with cls._map_lock:
            if sid not in cls._session_locks:
                cls._session_locks[sid] = threading.Lock()
            return cls._session_locks[sid]

    @classmethod
    def _peek_lock(cls, session_id: Any) -> threading.Lock | None:
        """락 항목을 만들지 않고 기존 락만 조회합니다 (읽기 전용 경로용)."""
        sid = cls._canonical_sid(session_id)
        with cls._map_lock:
            return cls._session_locks.get(sid)

    @staticmethod
    def _canonical_sid(sid: Any) -> str:
        """Session id identity is its string form (round-7/8 pins)."""
        return sid if isinstance(sid, str) else str(sid)

    @classmethod
    def _remember_context_sid(cls, sid: Any) -> str:
        """Store the canonical session id in the contextvar and return it.

        Single writer for ``_session_id_var``: every context update (explicit
        setter, Streamlit context capture, reset) must canonicalize through
        ``_canonical_sid`` so the var can never hold a non-string id that
        splits state from its string form (round-7/8/14 pins).
        """
        canonical = cls._canonical_sid(sid)
        _session_id_var.set(canonical)
        return canonical

    @classmethod
    def _resolve_sid(cls, session_id: Any) -> str:
        """Resolve an explicit session id; context fallback only for None/"".

        Falsy-but-explicit ids (0, False) canonicalize to their own session
        ("0"/"False") instead of silently routing into the context session
        (round-14 pin).
        """
        if session_id is None or session_id == "":
            return cls._canonical_sid(cls.get_session_id())
        return cls._canonical_sid(session_id)

    @classmethod
    def _acquire_generation_turn(cls, sid: str) -> None:
        """Register one in-flight generation turn for the session."""
        sid = cls._canonical_sid(sid)
        with cls._map_lock:
            cls._active_turn_counts[sid] = cls._active_turn_counts.get(sid, 0) + 1

    @classmethod
    def _release_generation_turn(cls, sid: str) -> None:
        """Release one in-flight generation turn (floor at zero)."""
        sid = cls._canonical_sid(sid)
        with cls._map_lock:
            remaining = cls._active_turn_counts.get(sid, 0) - 1
            if remaining > 0:
                cls._active_turn_counts[sid] = remaining
            else:
                cls._active_turn_counts.pop(sid, None)

    @classmethod
    def generation_turn_active(cls, sid: str) -> bool:
        """True while any generation turn is in flight for the session."""
        with cls._map_lock:
            return cls._active_turn_counts.get(cls._canonical_sid(sid), 0) > 0

    @classmethod
    def begin_generation_turn(cls, sid: str, *, clear_cancel: bool = False) -> None:
        """Register one in-flight turn and arm the generating flag."""
        sid = cls._canonical_sid(sid)
        cls._acquire_generation_turn(sid)
        if clear_cancel:
            cls.set(
                session_id=sid,
                is_generating_answer=True,
                generation_cancel=False,
            )
        else:
            cls.set(session_id=sid, is_generating_answer=True)

    @classmethod
    def clear_generation_flags(cls, sid: str) -> None:
        """Explicitly reset both generation flags (recovery/reset paths)."""
        sid = cls._canonical_sid(sid)
        cls.set(
            session_id=sid,
            is_generating_answer=False,
            generation_cancel=False,
        )

    @classmethod
    def finish_generation_turn(cls, sid: str) -> None:
        """Release one turn; idle sessions clear both generation flags.

        The last finisher owns the flag clear so concurrent turns cannot
        idle the session while another turn is still running (round-12 pin).
        """
        sid = cls._canonical_sid(sid)
        cls._release_generation_turn(sid)
        if not cls.generation_turn_active(sid):
            cls.clear_generation_flags(sid)

    @classmethod
    def _remember_cleared_build_token(cls, sid: str, token: str) -> None:
        sid = cls._canonical_sid(sid)
        with cls._map_lock:
            cls._cleared_build_tokens[sid] = token
            while len(cls._cleared_build_tokens) > MAX_ACTIVE_SESSIONS * 4:
                cls._cleared_build_tokens.pop(next(iter(cls._cleared_build_tokens)))

    @classmethod
    def _cleared_build_token_for(cls, sid: str) -> str | None:
        with cls._map_lock:
            return cls._cleared_build_tokens.get(cls._canonical_sid(sid))

    @classmethod
    def _session_lock_ctx(cls, sid: str, create: bool = True):
        sid = cls._canonical_sid(sid)
        """삭제-후-재생성 경합에도 상호배제가 깨지지 않는 세션 락 컨텍스트.

        락 객체를 페치한 뒤 획득할 수 있는데, 그 사이에 삭제가 항목을
        제거하면 페치한 객체는 고아가 된다. 획득 직후 ``_map_lock`` 안에서
        레지스트리가 여전히 같은 객체를 가리키는지 검증하고, 다르면
        해제하고 현재 항목으로 재시도한다. 삭제 경로가 항목을 제거해도
        대기 중이던 호출자는 고아 락이 아니라 새 락으로 진입한다.

        ``create=False``이면 락 항목도 세션도 없는 경우 락 없이 ``None``을
        yield한다 (읽기 전용 경로가 유령 락을 만들지 않는다). 세션은
        있는데 락 항목만 없는 경우(``_get_state`` 직접 생성)에는 락을
        만들어 진입한다.
        """

        @contextlib.contextmanager
        def _ctx():
            if not create and cls._peek_lock(sid) is None:
                with cls._map_lock:
                    exists = sid in cls._fallback_sessions
                if not exists:
                    yield None
                    return
            while True:
                fetched = cls._acquire_lock(sid)
                if hasattr(fetched, "acquire"):
                    # 실락 경로: 획득 후 레지스트리 동일성을 검증한다.
                    fetched.acquire()
                    try:
                        with cls._map_lock:
                            valid = cls._session_locks.get(sid) is fetched
                        if valid:
                            yield fetched
                            return
                    finally:
                        fetched.release()
                else:
                    # _acquire_lock을 컨텍스트 매니저로 대체한 테스트 더블 등:
                    # 대체재가 락 획득을 대신하므로 그대로 신뢰한다.
                    with fetched as lock:
                        yield lock
                        return

        return _ctx()

    @classmethod
    def _drop_session_lock(cls, session_id: str, lock_obj: Any) -> None:
        """Drop a dead session's lock registry entry after release.

        briefly re-acquires the old lock so any current holder finishes
        first; fetchers that grabbed the old lock meanwhile revalidate
        against the registry and retry onto a fresh lock (round-11 pin).
        """
        if lock_obj is None or not hasattr(lock_obj, "acquire"):
            return
        session_id = cls._canonical_sid(session_id)
        lock_obj.acquire()
        try:
            with cls._map_lock:
                if cls._session_locks.get(session_id) is lock_obj:
                    cls._session_locks.pop(session_id, None)
        finally:
            lock_obj.release()

    @classmethod
    def get_session_id(cls) -> str:
        """현재 컨텍스트의 세션 ID를 결정합니다.

        우선순위: 명시적으로 설정된 contextvar → Streamlit 세션 → "default".
        스레드 이름 기반의 임의 세션 생성은 제거했습니다 (교차 사용자 상태 누출 방지).
        세션이 필요한 코드는 반드시 session_id를 명시적으로 전달해야 합니다.
        """
        sid = cls._canonical_sid(_session_id_var.get())
        if sid and sid != "default":
            return sid

        if cls._is_streamlit_running():
            try:
                from streamlit.runtime.scriptrunner import get_script_run_ctx

                ctx = get_script_run_ctx()
                if ctx and ctx.session_id:
                    return cls._remember_context_sid(ctx.session_id)
            except (ImportError, RuntimeError, AttributeError) as exc:
                logger.debug(
                    "[SESSION] Streamlit 컨텍스트 조회 실패, 폴백 사용: %s", exc
                )

        return "default"

    @classmethod
    def set_session_id(cls, session_id: str):
        if session_id is None or session_id == "":
            return
        # Canonicalize through the single identity helper (round-7/8/14
        # pins): an int id stored raw splits state from the same logical id
        # used as a string later. Falsy-but-explicit ids (0, False) keep
        # their own string-form session ("0"/"False") instead of being
        # dropped as no-ops.
        cls._remember_context_sid(session_id)

    @classmethod
    def _get_state(cls, session_id: str | None = None) -> dict[str, Any]:
        """항상 전역 폴백 저장소를 반환하며 접근 시간을 갱신합니다."""
        sid = cls._resolve_sid(session_id)

        pdf_path_to_remove: str | None = None
        eviction_mirror_keys: MutableSet[str] = set()
        with cls._map_lock:
            if sid not in cls._fallback_sessions:
                # A delete in flight wins over creation (round-15 pin):
                # _get_state must not resurrect a mid-delete session into
                # the registry; the transient state below is never stored.
                _is_deleting = sid in cls._deleting_sessions
                if (
                    not _is_deleting
                    and len(cls._fallback_sessions) >= MAX_ACTIVE_SESSIONS
                ):
                    pdf_path_to_remove, eviction_mirror_keys = (
                        cls._evict_oldest_session_locked()
                    )
                new_state = cls.DEFAULT_SESSION_STATE.copy()
                new_state["messages"] = []
                new_state["status_logs"] = []
                # Mutable defaults must not be shared: DEFAULT_SESSION_STATE
                # holds a single {} for doc_pool, so a shallow copy would alias
                # it across all sessions (cross-session contamination).
                new_state["doc_pool"] = {}
                # [FIX-INIT-SYNC] UI가 첫 렌더링 프레임에 기본 SSoT 값을 읽을 수 있도록
                # 백엔드 전용 객체를 제외한 초기 키들을 dirty로 마킹한다.
                initial_keys = set(new_state.keys()) - cls._NON_UI_SYNC_KEYS
                new_state["_dirty_keys"] = initial_keys
                # 삭제 tombstone: delete()로 제거된 키는 UI 미러에서도 제거해야
                # 하므로 별도 집합에 보관한다 (sync_to_streamlit이 소비).
                new_state["_deleted_keys"] = set()
                # 더티 버전: sync 스냅샷 이후 동일 키 재쓰기를 감지한다.
                # 스냅샷 시점 버전을 기록하고, 소비 시 버전이 동일할 때만
                # 해소한다 (버전 불일치 = 전달되지 않은 V2 존재 → 잔류).
                new_state["_dirty_versions"] = dict.fromkeys(initial_keys, 1)
                new_state["last_accessed"] = time.time()
                if _is_deleting:
                    state = new_state
                else:
                    # Re-initializing a previously deleted sid clears its
                    # tombstone so the new session is addressable again.
                    cls._deleted_session_tombstones.discard(sid)
                    cls._fallback_sessions[sid] = new_state
                    logger.debug(f"[SESSION] 신규 세션 저장소 생성: {sid}")
                    state = new_state
            else:
                state = cls._fallback_sessions[sid]
            state["last_accessed"] = time.time()

        # Mirror cleanup calls the UI adapter — only after _map_lock is
        # released (module contract: adapter calls outside lock sections).
        if eviction_mirror_keys:
            cls._clear_ui_mirror(eviction_mirror_keys)
        if pdf_path_to_remove:
            cls.safe_remove_file(pdf_path_to_remove)

        return state

    @classmethod
    def _evict_oldest_session_locked(cls) -> tuple[str | None, MutableSet[str]]:
        """가장 오래 사용되지 않은 세션을 퇴출합니다 (_map_lock 보유 중 호출).

        - 답변 생성/스트리밍 중인 세션(is_generating_answer)은 퇴출 대상에서
          제외합니다. 순수 LRU로 퇴출하면 스트리밍 세션이 도중에 사라집니다.
        - 잡혀 있는 세션 락을 pop하면 상호배제가 깨지므로, 해제된 락만
          정리합니다.
        - 락 순서는 세션별 락 → _map_lock 이다. _map_lock을 잡은 상태에서
          희생 세션 락을 블로킹 획득하면 순서 역전 데드락이므로, 논블로킹으로
          선점하고 실패하면 이번 퇴출을 건너뛴다.
        """
        oldest_sid: str | None = None
        oldest_ts = float("inf")
        now = time.time()
        for candidate, state in cls._fallback_sessions.items():
            if candidate == "default":
                continue
            # 생성 중인 세션은 last_accessed가 갱신되는 동안(=활성 스트리밍)만
            # 보호한다. 끊긴 세션은 is_generating_answer가 True로 굳어 있어도
            # MAX_GENERATION_SECONDS 이상 유휴 상태이므로 퇴출 대상에 포함한다.
            if (
                state.get("is_generating_answer")
                and (now - state.get("last_accessed", 0.0))
                <= cls.MAX_GENERATION_SECONDS
            ):
                continue
            lock = cls._session_locks.get(candidate)
            if lock is not None and lock.locked():
                # 진행 중인 기록자가 있다. 상태 해체·파일 삭제를 미룬다.
                continue
            ts = state.get("last_accessed", 0)
            if ts < oldest_ts:
                oldest_ts = ts
                oldest_sid = candidate
        if oldest_sid is None:
            return None, set()

        lock = cls._session_locks.get(oldest_sid)
        if lock is not None and not lock.acquire(blocking=False):
            # 후보 선정 이후 작성자가 락을 잡았다. 이번 퇴출만 포기한다.
            return None, set()
        mirror_keys: MutableSet[str] = set()
        try:
            pdf_path = cls._delete_session_locked(
                oldest_sid, mirror_keys_out=mirror_keys
            )
            logger.warning(
                f"[SESSION] 활성 세션 상한({MAX_ACTIVE_SESSIONS}) 도달, "
                f"가장 오래된 세션 퇴출: {oldest_sid}"
            )
        finally:
            if lock is not None:
                lock.release()
        # Drop the registry entry only after releasing the victim lock
        # (round-11 pin): waiters holding the old lock revalidate against
        # the registry and retry onto a fresh lock. Mirror cleanup is
        # deferred to the caller (_get_state clears it outside _map_lock).
        if lock is not None and cls._session_locks.get(oldest_sid) is lock:
            cls._session_locks.pop(oldest_sid, None)
        return pdf_path, mirror_keys

    @classmethod
    def init_session(cls, session_id: str | None = None):
        """세션을 초기화합니다. Streamlit 동기화는 sync_to_streamlit에서 수행합니다."""
        if session_id:
            cls.set_session_id(session_id)

        sid = cls._resolve_sid(session_id)
        cls._get_state(sid)
        logger.debug(f"[SESSION] 세션 초기화 완료: {sid}")

    @classmethod
    def sync_to_streamlit(cls, session_id: str | None = None, key: str | None = None):
        """Streamlit UI 컨텍스트에서 세션 상태를 동기화합니다.
        선택적으로 특정 키만 동기화할 수 있습니다.
        """
        if not cls._is_streamlit_running():
            return

        try:
            from streamlit.runtime.scriptrunner import get_script_run_ctx

            if not get_script_run_ctx():
                return
        except Exception:
            return

        sid = cls._resolve_sid(session_id)

        # 상태를 _map_lock 안에서 취득 (퇴출/삭제 경합 제거)
        with cls._map_lock:
            state = cls._fallback_sessions.get(sid)
        if state is None:
            # 아직 없는 세션이면 생성 (기존 동작 유지)
            state = cls._get_state(sid)

        # 더티 키와 값을 세션 락 안에서 함께 스냅샷하여 TOCTOU, 부분 읽기,
        # 별칭(UI가 내부 리스트 공유) 문제를 제거합니다.
        # deliver-then-consume: 쓰기 성공한 키만 더티에서 제거한다. 쓰기 실패 시
        # 더티를 복원해 다음 sync에서 재시도한다 (영구 desync 방지).
        # 버전 기반 consume: 스냅샷 이후 동일 키 재쓰기(V2)가 끼면 버전을
        # 비교해 해소하지 않고 잔류시킨다 (Lost-Update 방지).
        values: dict[str, Any] = {}
        target_keys: set[str] = set()
        snap_versions: dict[str, int] = {}
        with cls._session_lock_ctx(sid):
            versions = state.setdefault("_dirty_versions", {})

            def _stage(k: str) -> None:
                # 모든 dirty 키를 버전과 함께 스냅샷한다. 백엔드 전용 키는
                # 값을 UI로 내보내지 않고(메모리 격리) ``target_keys``에만
                # 포함해 dirty 해소 대상으로 삼는다 — 그렇지 않으면 이 키들이
                # ``_dirty_keys``에 영구 잔류해 매 sync마다 재시도된다.
                try:
                    snap_versions[k] = int(versions.get(k, 0))
                except (TypeError, ValueError):
                    snap_versions[k] = 0
                target_keys.add(k)
                if k not in cls._NON_UI_SYNC_KEYS:
                    # The mirror must keep the values as they were at this point.
                    # A later in-place append to a shared list would otherwise
                    # show up in the UI before the next sync.
                    values[k] = copy.deepcopy(state[k])

            # 삭제 tombstone 스냅샷: state에 이미 없으므로 values에 담지 않고
            # 별도로 전달한다. set() 후 add는 동일 키 부활(set)과의 경합에서
            # tombstone이 지지 않도록 스냅샷 시점에 고정한다.
            tombstones = state.setdefault("_deleted_keys", set()).copy()
            if key:
                if key in state:
                    _stage(key)
                deleted_keys = {key} & tombstones
            else:
                dirty = state["_dirty_keys"].copy()
                for k in dirty:
                    if k in state:
                        _stage(k)
                deleted_keys = tombstones

        # 값이 하나도 없더라도 소비 대상(target_keys)이 있으면 진행한다 —
        # 백엔드 전용 키만 dirty인 경우에도 dirty 해소를 위해 필요하다.
        if not target_keys and not deleted_keys:
            return

        if cls._ui_sync is not None:
            failed: set[str] = set()
            for k, val in values.items():
                try:
                    cls._ui_sync.write(k, val)
                except (RuntimeError, KeyError, ValueError):
                    failed.add(k)
                    logger.error(
                        "[SESSION] UI 미러링 실패, 더티 복원: %s", k, exc_info=True
                    )
            # 삭제 전파: 어댑터가 delete를 지원하면 호출, 미지원이면
            # best-effort로 스킵한다 (tombstone은 해소해 누수 방지).
            delete_fn = getattr(cls._ui_sync, "delete", None)
            failed_deletes: set[str] = set()
            if callable(delete_fn):
                for k in deleted_keys:
                    try:
                        delete_fn(k)
                    except (RuntimeError, KeyError, ValueError):
                        failed_deletes.add(k)
                        logger.error(
                            "[SESSION] UI 삭제 전파 실패, tombstone 복원: %s",
                            k,
                            exc_info=True,
                        )
            succeeded = target_keys - failed
            delivered_deletes = deleted_keys - failed_deletes
            if succeeded or failed or delivered_deletes or failed_deletes:
                with cls._session_lock_ctx(sid):
                    cur = cls._fallback_sessions.get(sid)
                    if cur is not None:
                        cur_versions = cur.setdefault("_dirty_versions", {})
                        still_dirty = set()
                        for k in succeeded:
                            try:
                                cur_ver = int(cur_versions.get(k, 0))
                            except (TypeError, ValueError):
                                cur_ver = 0
                            if cur_ver != snap_versions.get(k, 0):
                                # 스냅샷 이후 재쓰기 발생 → 해소하지 않는다.
                                still_dirty.add(k)
                        cur["_dirty_keys"].difference_update(succeeded - still_dirty)
                        cur["_dirty_keys"].update(still_dirty)
                        cur["_dirty_keys"].update(failed)
                        cur.setdefault("_deleted_keys", set()).difference_update(
                            delivered_deletes
                        )
                        cur.setdefault("_deleted_keys", set()).update(failed_deletes)
        else:
            # 어댑터 미설치(core 단독/테스트) 시에도 버전 기반으로 소비한다.
            with cls._session_lock_ctx(sid):
                cur = cls._fallback_sessions.get(sid)
                if cur is not None:
                    cur_versions = cur.setdefault("_dirty_versions", {})
                    still_dirty = set()
                    for k in target_keys:
                        try:
                            cur_ver = int(cur_versions.get(k, 0))
                        except (TypeError, ValueError):
                            cur_ver = 0
                        if cur_ver != snap_versions.get(k, 0):
                            still_dirty.add(k)
                    cur["_dirty_keys"].difference_update(target_keys - still_dirty)
                    cur["_dirty_keys"].update(still_dirty)
                    cur.setdefault("_deleted_keys", set()).difference_update(
                        deleted_keys
                    )

    @classmethod
    def has_pending_ui_sync(cls, session_id: str | None = None) -> bool:
        """세션 저장소에 아직 UI로 미러링되지 않은 변경이 있는지 확인합니다.

        ``sync_to_streamlit``이 소비하는 ``_dirty_keys`` 집합을 잠금 하에
        조회하여, 변경이 없으면 UI 브릿지가 스냅샷/복원/동기화 작업을
        생략할 수 있게 합니다. SSoT 신호만 사용하므로 위젯 상태 보호
        (SyncRegistry)와 무관하게 동작합니다.
        """
        sid = cls._resolve_sid(session_id)
        with cls._session_lock_ctx(sid, create=False) as lock:
            if lock is None:
                return False
            state = cls._fallback_sessions.get(sid)
            if state is None:
                return False
            return bool(state["_dirty_keys"]) or bool(
                state.setdefault("_deleted_keys", set())
            )

    @classmethod
    def get(
        cls,
        key: str,
        default: Any = None,
        session_id: str | None = None,
        create: bool = False,
    ) -> Any:
        """세션 상태에서 값을 가져옵니다.

        SSoT 우선: 폴백 저장소(``_fallback_sessions``)가 authoritative source이며
        UI 미러(``_ui_sync``)보다 항상 먼저 조회한다. UI에 아직 미러링되지 않은
        fresh 쓰기(dirty)가 미러의 stale 값을 덮어쓰는 역전을 방지하기 위한
        의도적 순서다. 위젯 편집값처럼 UI에만 먼저 존재하는 키는 폴백 miss
        이후에 UI 어댑터에서 읽는다.
        스레드 안전성: 세션별 락(_acquire_lock)을 전체 읽기 작업 동안
        유지하여 concurrent set()/add_message() 등으로부터 원자적 읽기를 보장합니다.
        잠금 순서: _acquire_lock(sid) → _map_lock (add_message/add_status_log과 일관).
        """
        sid = cls._resolve_sid(session_id)

        with cls._session_lock_ctx(sid, create=create) as lock:
            if lock is None:
                state = None
                deleted = False
            else:
                state = cls._fallback_sessions.get(sid) if not create else None
                if create:
                    state = cls._get_state(sid)
                if state is not None and key in state:
                    return cls._copy_value(state[key])
                deleted = bool(
                    state is not None and key in state.get("_deleted_keys", ())
                )

        if not deleted and cls._is_streamlit_running():
            try:
                from streamlit.runtime.scriptrunner import get_script_run_ctx

                if get_script_run_ctx() and cls._ui_sync is not None:
                    # Only consult the live UI store on fallback miss. Without
                    # an adapter the global fallback store remains the
                    # authoritative source (e.g. in tests or headless consumers).
                    # Copy on the way out (round-1 interrogate pin): the SSoT
                    # path above copies via _copy_value, and the UI store
                    # must get the same isolation or caller mutation rewrites
                    # the live UI session state.
                    return cls._copy_value(cls._ui_sync.read(key, default))

            except (ImportError, RuntimeError, AttributeError) as exc:
                logger.debug(
                    "[SESSION] Streamlit 세션 상태 조회 실패, 폴백 사용: %s", exc
                )
        return default

    @classmethod
    def get_many(cls, keys: Any, session_id: str | None = None) -> dict[str, Any]:
        """여러 키를 세션 락 1회 획득으로 일관되게 읽습니다.

        키별 분리된 get() 호출 사이에 다른 빌드가 커밋하면 서로 다른
        시점의 값이 섞인다 (엔진 쌍 검증 등). 이 메서드는 단일 스냅샷을
        반환하며 값은 get()와 동일하게 복사한다. 폴백 저장소만 읽는다
        (엔진 등 SSoT 전용 키의 원자 스냅샷이 목적).
        """
        sid = cls._resolve_sid(session_id)
        result: dict[str, Any] = {}
        with cls._session_lock_ctx(sid, create=False) as lock:
            if lock is None:
                return result
            state = cls._fallback_sessions.get(sid)
            if state is None:
                return result
            for key in keys:
                if key in state:
                    result[key] = cls._copy_value(state[key])
        return result

    @classmethod
    def any_session_flag(cls, *keys: str) -> bool:
        """활성 세션 중 지정된 플래그 키가 하나라도 참(truthy)인지 확인합니다.

        백그라운드 워밍업/프리로드 스레드처럼 ScriptRunContext가 없는 컨텍스트에서
        SessionManager.get()을 호출하면 항상 "default" 세션만 조회해 실제 사용자
        세션(UUID)의 상태를 놓치는 문제를 방지합니다.
        """
        if not keys:
            return False
        with cls._map_lock:
            candidates = list(cls._fallback_sessions)
        for sid in candidates:
            with cls._session_lock_ctx(sid, create=False) as lock:
                if lock is None:
                    continue
                state = cls._fallback_sessions.get(sid)
                if state is not None and any(bool(state.get(k)) for k in keys):
                    return True
        return any(bool(cls.get(k)) for k in keys)

    @classmethod
    def _mark_dirty_locked(cls, state: dict[str, Any], keys: Set[str]) -> None:
        """세션 락 보유 중에 더티 집합과 버전 카운터를 함께 갱신한다."""
        state.setdefault("_dirty_keys", set()).update(keys)
        versions = state.setdefault("_dirty_versions", {})
        for k in keys:
            try:
                versions[k] = int(versions.get(k, 0)) + 1
            except (TypeError, ValueError):
                versions[k] = 1

    @classmethod
    def set(
        cls,
        key: str | None = None,
        value: Any = None,
        session_id: str | None = None,
        **kwargs,
    ):
        """단일 또는 다중 세션 데이터를 업데이트합니다."""
        if session_id is None:
            session_id = kwargs.pop("current_sid", None)
        sid = cls._resolve_sid(session_id)

        updates = kwargs.copy()
        if key is not None:
            updates[key] = value

        # A delete in flight for this sid wins over a concurrent writer:
        # writing now would resurrect the session mid-delete (round-11). A
        # terminally deleted sid (tombstone) also wins: late writers must not
        # resurrect a deleted session (round-15).
        with cls._map_lock:
            if sid in cls._deleting_sessions or sid in cls._deleted_session_tombstones:
                return

        # Hold the per-session lock before reading state (mirrors add_message)
        # to prevent TOCTOU races with concurrent delete_session/reset_all_state.
        _entry_generation = cls.get_session_generation(sid)
        with cls._session_lock_ctx(sid):
            # A delete/reset that landed while this writer waited for the
            # lock must not be undone by recreating the session
            # (round-11 interrogate pin): if the state vanished and the
            # generation moved since entry, this write is stale.
            with cls._map_lock:
                _existed = sid in cls._fallback_sessions
                _gen_now = cls._session_generations.get(sid, 0)
            if not _existed and _gen_now != _entry_generation:
                logger.debug("[SESSION] stale set() after delete ignored: %s", sid)
                return
            state = cls._get_state(sid)
            written: set[str] = set()
            for k, v in updates.items():
                if (
                    k == "build_state"
                    and v is not None
                    and not isinstance(v, BuildState)
                ):
                    # Only BuildState payloads (or an explicit None clear)
                    # may touch the slot via the generic path (round-8
                    # interrogate pin): a plain dict used to bypass the
                    # terminal guard and replace the SSoT with an untyped
                    # payload.
                    logger.debug(
                        "[SESSION] non-BuildState build_state write ignored: %s", sid
                    )
                    continue
                if k == "build_state" and isinstance(v, BuildState):
                    # The generic write path must not resurrect or overwrite a
                    # terminal build, nor overwrite a live build with a
                    # foreign-token snapshot (terminal or not). Legitimate
                    # creation/clearing goes through init_build_state/reset
                    # paths (direct dict writes under the same lock) or a
                    # None clear here. Planting a fresh build on an empty
                    # slot stays allowed, but the exact snapshot removed by
                    # a reset/None-clear must not resurrect the slot.
                    current = state.get("build_state")
                    if isinstance(current, BuildState):
                        rejected = (
                            is_terminal(current.phase)
                            or is_terminal(v.phase)
                            or v.build_token != current.build_token
                            or (
                                v.attempt,
                                v.started_at,
                                v.file_name,
                                v.file_hash,
                            )
                            != (
                                current.attempt,
                                current.started_at,
                                current.file_name,
                                current.file_hash,
                            )
                        )
                        if not rejected and not is_terminal(current.phase):
                            rejected = (
                                v.pct < current.pct
                                or _PHASE_RANK[v.phase] < _PHASE_RANK[current.phase]
                            )
                    else:
                        cleared_token = state.get(
                            "_cleared_build_token"
                        ) or cls._cleared_build_token_for(sid)
                        rejected = bool(cleared_token) and (
                            v.build_token == cleared_token
                        )
                    if rejected:
                        logger.debug(
                            "[SESSION] stale build_state write ignored: %s", sid
                        )
                        continue
                    # Copy on write: later caller-side mutation of the handed
                    # object must not rewrite stored state outside the lock.
                    v = copy.copy(v)
                elif k == "build_state" and v is None:
                    current = state.get("build_state")
                    if isinstance(current, BuildState):
                        state["_cleared_build_token"] = current.build_token
                        cls._remember_cleared_build_token(sid, current.build_token)
                if k != "build_state":
                    # Copy on write (mirrors the read-side ``_copy_value``):
                    # later caller-side mutation of the handed container
                    # must not rewrite stored state outside the lock. The
                    # write path copies one level deep into nested plain
                    # dict/list values so nested field mutation after set()
                    # cannot rewrite stored SSoT outside the lock.
                    v = cls._copy_value_for_write(v)
                state[k] = v
                written.add(k)
                # 부활한 키의 tombstone 제거 (삭제-후-재생성 경합 해소)
                state.setdefault("_deleted_keys", set()).discard(k)
                if logger.isEnabledFor(
                    logging.DEBUG
                ):  # 👈 DEBUG 레벨일 때만 문자열 포맷팅 실행
                    if k in cls._NON_UI_SYNC_KEYS:
                        logger.debug(
                            "[DEBUG] SessionManager.set: %s %s=<non-ui>", sid, k
                        )
                    else:
                        logger.debug(f"[DEBUG] SessionManager.set: {sid} {k}={v}")
            if written:
                cls._mark_dirty_locked(state, written)

    @classmethod
    def delete(cls, key: str, session_id: str | None = None):
        """세션 상태에서 특정 키를 삭제합니다.

        삭제는 UI 미러에도 전파되어야 하므로 tombstone(``_deleted_keys``)을
        남기고, 소비된 dirty에서는 제거한다. ``sync_to_streamlit``이 다음
        동기화에서 tombstone을 소비한다.
        """
        sid = cls._resolve_sid(session_id)

        with cls._session_lock_ctx(sid, create=False) as lock:
            if lock is None:
                return
            if sid in cls._fallback_sessions:
                state = cls._fallback_sessions[sid]
                if key in state:
                    del state[key]
                state["_dirty_keys"].discard(key)
                state.setdefault("_deleted_keys", set()).add(key)

    @classmethod
    def _copy_value(cls, value: Any) -> Any:
        """반환값의 최상위 컨테이너만 복사해 호출자와의 별칭을 끊는다.

        이전에는 plain 컨테이너 전체를 재귀 복사(``_copy_plain``)했다.
        그러나 RAG 메시지는 문서 metadata(``page_coords``/``word_coords``)
        평탄 구조와 수많은 메시지 dict를 포함해, 매 rerun마다 수만~수십만
        개의 임시 객체를 새로 할당하고 GC 부담을 유발했다. 지금은 최상위
        list/dict만 얕게 복사하여:

        - ``list.append``/``dict[k]=v`` 같은 제자리 컨테이너 변이가 저장소로
          새어드는 것을 막고 (torn read/race 방지),
        - 중첩 데이터와 불투명 객체(엔진/클라이언트/락)는 복사하지 않아
          O(N) 재귀 순회/할당 비용을 제거한다.

        dict/list 서브클래스(``FriendlyError`` 등)는 ``type is`` 가드로
        참조를 유지한다 — 재구성 시 ``__eq__``/``.message`` 등 동작이
        깨지기 때문이다.

        ``BuildState``는 예외다: 필드가 전부 불변 스칼라라 얕은 복사로 완전
        격리되며(get_build_state와 동일), live 객체를 돌려주면 락 밖 변이가
        SSoT를 찢고 finalize의 터미널/토큰 가드까지 무력화한다.
        """
        if isinstance(value, BuildState):
            return copy.copy(value)
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        if type(value) is list:
            return value[:]
        if type(value) is dict:
            return value.copy()
        return value

    @classmethod
    def _copy_value_for_write(cls, value: Any) -> Any:
        """Caller-supplied containers copied one level deep on the write path.

        Mirrors ``get_messages``'s one-level read copy: the top-level list/dict
        is copied, and plain dict/list values inside are copied one level deep
        so post-call caller mutation of nested fields (citations, metadata,
        etc.) cannot rewrite stored SSoT outside the lock. Opaque values
        (Document, engines, locks) and dict/list subclasses are left as
        references (same contract as ``_copy_value``). This is write-path only;
        reads intentionally stay shallow via ``_copy_value`` for perf
        (page_coords etc.), with ``get_messages`` as the deep accessor.
        """
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        if type(value) is list:
            return [cls._copy_container_item(v) for v in value]
        if type(value) is dict:
            return {k: cls._copy_container_item(v) for k, v in value.items()}
        return value

    @staticmethod
    def _copy_container_item(v: Any) -> Any:
        """One level deep copy of a container item (dict or list).

        A plain dict is shallow-copied but its list values are copied; a plain
        list is shallow-copied but its dict items are copied. Opaque values and
        dict/list subclasses are left as references.
        """
        if type(v) is dict:
            copied: dict[str, Any] = {}
            for kk, vv in v.items():
                if type(vv) is list:
                    copied[kk] = [dict(it) if type(it) is dict else it for it in vv]
                elif type(vv) is dict:
                    copied[kk] = dict(vv)
                else:
                    copied[kk] = vv
            return copied
        if type(v) is list:
            return [dict(it) if type(it) is dict else it for it in v]
        return v

    @classmethod
    def get_messages(cls, session_id: str | None = None) -> list[dict[str, Any]]:
        messages = cls.get("messages", [], session_id=session_id)
        if type(messages) is not list:
            return messages
        # ``get`` copies only the top-level list; the message dicts inside
        # stayed aliased, so caller-side edits (outside the session lock)
        # rewrote stored state. Copy each plain message dict plus its plain
        # list/dict values one level deep, including plain dict items inside
        # list values (citations) — opaque values (Document 등)는 그대로
        # 둔다. This stays O(messages) shallow work; the recursive
        # plain-container copy _copy_value deliberately removed for perf
        # (page_coords 등 거대 구조) is not reintroduced.
        copied: list[Any] = []
        for message in messages:
            if type(message) is dict:
                item = dict(message)
                for key, value in item.items():
                    if type(value) is list:
                        item[key] = [dict(v) if type(v) is dict else v for v in value]
                    elif type(value) is dict:
                        item[key] = dict(value)
                copied.append(item)
            else:
                copied.append(message)
        return copied

    @classmethod
    def add_message(
        cls,
        role: str,
        content: str,
        msg_type: str = "general",
        session_id: str | None = None,
        **kwargs,
    ):
        sid = cls._resolve_sid(session_id)
        # A delete in flight or terminally deleted sid wins over a concurrent
        # writer: add_message must not resurrect a deleted session (round-15).
        with cls._map_lock:
            if sid in cls._deleting_sessions or sid in cls._deleted_session_tombstones:
                return
        if kwargs.get("documents"):
            from core.retriever_factory import to_lean_documents

            kwargs["documents"] = to_lean_documents(kwargs["documents"])

        # Copy caller-owned containers on the way in (round-3 interrogate
        # pin), mirroring get_messages' one-level read copy: without this,
        # post-call mutation of the caller's citations list/dicts rewrote
        # the stored SSoT message. Opaque values (Document 등)는 그대로 둔다.
        for key, value in list(kwargs.items()):
            if type(value) is list:
                kwargs[key] = [dict(v) if type(v) is dict else v for v in value]
            elif type(value) is dict:
                kwargs[key] = dict(value)

        # Hold the per-session lock across the entire read-modify-write cycle
        # to prevent TOCTOU races with concurrent state["messages"] mutations.
        with cls._session_lock_ctx(sid):
            state = cls._get_state(sid)
            msg = {
                "msg_id": kwargs.pop("msg_id", str(uuid.uuid4())),
                "role": role,
                "content": content,
                "msg_type": msg_type,
                "timestamp": time.time(),
                **kwargs,
            }
            # Current list is mutated in-place (already referenced by state)
            current = state.get("messages", [])

            # Streaming message handling: if msg_id already exists, update it
            updated = False
            for i, existing_msg in enumerate(current):
                if existing_msg.get("msg_id") == msg["msg_id"]:
                    current[i].update(msg)
                    updated = True
                    break

            if not updated:
                current.append(msg)

            if len(current) > MAX_MESSAGE_HISTORY:
                # Trim creates a new list; assign it back to state
                state["messages"] = current[-MAX_MESSAGE_HISTORY:]
            elif not updated:
                state["messages"] = current

            cls._mark_dirty_locked(state, {"messages"})

    @classmethod
    def add_status_log(
        cls, msg: str, session_id: str | None = None, add_to_chat: bool = False
    ):
        """시스템 상태 로그를 기록합니다. (UX 개편: 영구 대화 목록 오염 방지를 위해 기본값 False 변경)"""
        sid = cls._resolve_sid(session_id)
        with cls._session_lock_ctx(sid):
            state = cls._get_state(sid)
            logs = state["status_logs"]
            if logs and logs[-1] == msg:
                return
            logs.append(msg)
            if len(logs) > 30:
                del logs[:-30]

            cls._mark_dirty_locked(state, {"status_logs"})

        if add_to_chat:
            cls.add_message("system", msg, msg_type="log", session_id=session_id)

    @classmethod
    def reset_all_state(cls, session_id: str | None = None):
        sid = cls._resolve_sid(session_id)
        # delete_session bumps the generation when it removes a live session;
        # bump explicitly only when there was nothing to delete so a reset
        # always advances the generation exactly once.
        if not cls.delete_session(sid):
            cls._bump_session_generation(sid)
        cls.init_session(sid)

    @classmethod
    def is_ready_for_chat(cls, session_id: str | None = None) -> bool:
        return bool(
            cls.get("pdf_processed", session_id=session_id)
            and cls.get("rag_engine", session_id=session_id)
            and not cls.get("is_building_rag", False, session_id=session_id)
            and not cls.get("needs_rag_rebuild", False, session_id=session_id)
            and not cls.get("needs_qa_chain_update", False, session_id=session_id)
        )

    @classmethod
    def reset_conversation(cls, session_id: str | None = None):
        """대화 상태(메시지 + chat_history 키 + 스트리밍 과도 상태)만 초기화합니다.

        문서/파이프라인/캐시 상태는 유지하며 채팅 타임라인만 비웁니다.
        RAG 그래프의 chat_history는 SessionManager의 messages에서 파생되므로
        (rag_core._get_recent_history) messages를 비우는 것으로 충분하며,
        만약 별도 chat_history 키가 남아 있으면 함께 제거합니다. 스트리밍
        과도 키(active_stream_msg_id/generation_cancel/streaming_buffer)는
        대화 상태이므로 함께 닫지만, 빌드 오류 같은 문서 상태는 유지합니다.
        """
        sid = cls._resolve_sid(session_id)
        cls._bump_session_generation(sid)
        with cls._session_lock_ctx(sid):
            state = cls._get_state(sid)
            state["messages"] = []
            if "chat_history" in state:
                del state["chat_history"]
                state.setdefault("_deleted_keys", set()).add("chat_history")
            state["pdf_annotations"] = []
            state["active_stream_msg_id"] = ""
            state["generation_cancel"] = False
            state["streaming_buffer"] = ""
            cls._mark_dirty_locked(
                state,
                {
                    "messages",
                    "pdf_annotations",
                    "active_stream_msg_id",
                    "generation_cancel",
                    "streaming_buffer",
                },
            )

    @classmethod
    def reset_for_new_file(cls, session_id: str | None = None):
        """새 문서 업로드 시 이전 대화 및 파일 상태를 원자적 배치로 초기화합니다."""
        cls.reset_conversation(session_id)
        cls.set(
            session_id=session_id,
            pdf_processed=False,
            rag_engine=None,
            active_faiss_retriever=None,
            active_bm25_retriever=None,
            active_retriever_embedder_key=None,
            file_hash=None,
            last_uploaded_file_name=None,
            pdf_file_path=None,
            total_pages=None,
            doc_stats=None,
            new_file_uploaded=False,
            is_building_rag=False,
            build_msg_id=None,
            active_stream_msg_id="",
            generation_cancel=False,
            perf_turn_start=None,
            perf_rerun_start=None,
            stream_finalized_no_rerun="",
            pdf_processing_error=None,
            rebuild_error=None,
            rebuild_cancelled=False,
            build_state=None,
            first_page_preview=None,
            pending_upload_persist=None,
            needs_rag_rebuild=False,
            needs_qa_chain_update=False,
            rag_build_complete_flag=False,
            current_page=1,
            pdf_annotations=[],
            manual_nav_ts=0,
        )
        cls.delete("pdf_target_page", session_id)
        cls.add_status_log("새 문서 분석 시작", session_id)

    # ------------------------------------------------------------------
    # doc_pool: 세션 문서 컬렉션 (멀티 문서 관리)
    # ------------------------------------------------------------------
    # 항목 스키마(JSON 안전 스칼라 dict, 삽입 순서 유지):
    #   {"file_hash": str, "file_name": str, "pdf_path": str,
    #    "total_pages": int | None, "ready": bool, "added_at": float}
    # ready는 빌드 완료(풀에서 리트리버 서빙 가능)를 의미한다.

    @classmethod
    def add_doc_to_pool(
        cls,
        file_hash: str,
        file_name: str,
        pdf_path: str,
        *,
        total_pages: int | None = None,
        ready: bool = False,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """세션 doc_pool에 문서를 등록/갱신한다 (file_hash 기준 upsert).

        같은 해시의 재등록은 삽입 순서를 유지한 채 필드를 갱신한다. 저장은
        1단계 복사본이라 호출자가 반환값을 사후 변이해도 SSoT가 덮어써지지
        않는다.
        """
        if not isinstance(file_hash, str) or not file_hash.strip():
            raise ValueError("add_doc_to_pool requires a non-empty file_hash")
        if not isinstance(pdf_path, str) or not pdf_path.strip():
            raise ValueError("add_doc_to_pool requires a non-empty pdf_path")
        sid = cls._resolve_sid(session_id)
        entry: dict[str, Any] = {
            "file_hash": file_hash,
            "file_name": str(file_name or ""),
            "pdf_path": pdf_path,
            "total_pages": int(total_pages) if total_pages is not None else None,
            "ready": bool(ready),
            "added_at": time.time(),
        }
        with cls._session_lock_ctx(sid):
            state = cls._get_state(sid)
            pool = state.get("doc_pool")
            if not isinstance(pool, dict):
                pool = {}
                state["doc_pool"] = pool
            stored = cls._copy_value_for_write(entry)
            # 기존 키 재할당은 위치를 유지한다(dict insertion order).
            pool[file_hash] = stored
            cls._mark_dirty_locked(state, {"doc_pool"})
            return dict(stored)

    @classmethod
    def get_doc_pool(cls, session_id: str | None = None) -> list[dict[str, Any]]:
        """doc_pool을 삽입 순서 list의 항목별 복사본으로 반환한다."""
        sid = cls._resolve_sid(session_id)
        with cls._session_lock_ctx(sid, create=False) as lock:
            if lock is None:
                return []
            state = cls._fallback_sessions.get(sid)
            if state is None:
                return []
            pool = state.get("doc_pool")
            if not isinstance(pool, dict):
                return []
            return [dict(entry) for entry in pool.values() if isinstance(entry, dict)]

    @classmethod
    def get_doc_entry(
        cls, file_hash: str, session_id: str | None = None
    ) -> dict[str, Any] | None:
        """단일 doc_pool 항목 복사본을 반환한다 (없으면 None)."""
        for entry in cls.get_doc_pool(session_id=session_id):
            if entry.get("file_hash") == file_hash:
                return entry
        return None

    @classmethod
    def remove_doc_from_pool(
        cls, file_hash: str, session_id: str | None = None
    ) -> bool:
        """doc_pool에서 문서를 제거한다. 존재했으면 True."""
        sid = cls._resolve_sid(session_id)
        with cls._session_lock_ctx(sid, create=False) as lock:
            if lock is None:
                return False
            state = cls._fallback_sessions.get(sid)
            if state is None:
                return False
            pool = state.get("doc_pool")
            if not isinstance(pool, dict) or file_hash not in pool:
                return False
            del pool[file_hash]
            cls._mark_dirty_locked(state, {"doc_pool"})
            return True

    @classmethod
    def mark_doc_pool_ready(
        cls,
        file_hash: str,
        *,
        total_pages: int | None = None,
        session_id: str | None = None,
    ) -> bool:
        """문서의 빌드 완료(ready)를 표시한다. 항목이 없으면 False."""
        sid = cls._resolve_sid(session_id)
        with cls._session_lock_ctx(sid, create=False) as lock:
            if lock is None:
                return False
            state = cls._fallback_sessions.get(sid)
            if state is None:
                return False
            pool = state.get("doc_pool")
            if not isinstance(pool, dict):
                return False
            entry = pool.get(file_hash)
            if not isinstance(entry, dict):
                return False
            entry["ready"] = True
            if total_pages is not None:
                entry["total_pages"] = int(total_pages)
            cls._mark_dirty_locked(state, {"doc_pool"})
            return True

    @classmethod
    def activate_doc(cls, file_hash: str, session_id: str | None = None) -> bool:
        """세션의 활성 문서를 doc_pool 항목으로 전환한다.

        전환에 성공하면 새 문서 업로드와 동일하게 대화/빌드 상태를 리셋한다
        (reset_for_new_file) — 이전 문서의 답변은 그 문서 소속이고 크로스
        문서 인용 점프는 아직 미지원이므로, 대화 유지 시 참조 점프가
        잘못된 문서를 가리키게 된다.

        - ready 항목: 리빌드 플래그를 세우지 않는다. 다음 쿼리의 prepare가
          리트리버 풀에서 적중하고, 엔진은 file_hash 불일치로 무효화된 뒤
          지연 재컴파일된다.
        - non-ready 항목: needs_rag_rebuild=True를 세워 메인 루프의
          디스패치 분기가 진행률 패널과 함께 빌드하게 한다.

        항목이 없으면 False를 반환하고 상태를 건드리지 않는다. 이미 활성
        문서면 리셋 없이 True.
        """
        entry = cls.get_doc_entry(file_hash, session_id=session_id)
        if entry is None:
            return False
        current = cls.get("file_hash", session_id=session_id)
        if current == file_hash:
            return True
        cls.reset_for_new_file(session_id)
        total_pages = entry.get("total_pages")
        cls.set(
            session_id=session_id,
            file_hash=file_hash,
            pdf_file_path=entry.get("pdf_path"),
            last_uploaded_file_name=entry.get("file_name") or None,
            total_pages=total_pages,
            total_pages_file_hash=file_hash if total_pages is not None else None,
            pdf_processed=bool(entry.get("ready")),
            needs_rag_rebuild=not entry.get("ready"),
        )
        # 이전 문서의 리트리버 포인터는 남으면 안 된다 (A1 self-heal이 풀에서
        # 대상 문서 항목을 다시 도출). reset_for_new_file은 faiss/bm25/embedder
        # 키만 지우므로 해시/스토어 신원 키는 여기서 제거한다.
        cls.delete("active_retriever_hash", session_id)
        cls.delete("active_retriever_store_id", session_id)
        return True

    @classmethod
    def get_build_state(cls, session_id: str | None = None) -> BuildState | None:
        """단일 빌드 상태 스냅샷을 반환한다 (없으면 None).

        저장소 live 객체가 아니라 얕은 복사본을 반환한다 — BuildState
        필드는 전부 불변 스칼라(str/Enum/float/None)이므로 얕은 복사로
        완전 격리된다. 외부 보유 참조의 락-밖 직접 변이(``build.phase = ...``)
        가 SSoT를 찢는 torn-write 경로를 차단한다. 변이는
        update/finalize/init 경로로만 수행한다.
        """
        sid = cls._resolve_sid(session_id)
        with cls._session_lock_ctx(sid, create=False) as lock:
            if lock is None:
                return None
            state = cls._fallback_sessions.get(sid)
            if state is None:
                return None
            build = state.get("build_state")
            if not isinstance(build, BuildState):
                return None
            return copy.copy(build)

    @classmethod
    def init_build_state(
        cls,
        file_name: str,
        file_hash: str = "",
        session_id: str | None = None,
    ) -> BuildState:
        """새 분석 시작: BuildState를 생성한다 (3B: 평탄 이중기록 폐지).

        단일 락 안에서 신구 상태를 함께 쓰므로 torn read가 없다.
        ``is_building_rag``/``rebuild_cancelled``/``rebuild_start_time``은
        입력 placeholder·업로드 가드 호환용으로만 유지한다.
        """
        sid = cls._resolve_sid(session_id)
        with cls._session_lock_ctx(sid):
            st = cls._get_state(sid)
            prev = st.get("build_state")
            prev_attempt = prev.attempt if isinstance(prev, BuildState) else 0
            try:
                legacy_attempt = int(st.get("rebuild_attempt", 0) or 0)
            except (TypeError, ValueError):
                legacy_attempt = 0
            build = initial_build_state(
                file_name,
                file_hash,
                attempt=max(prev_attempt, legacy_attempt),
            )
            st["build_state"] = build
            st["_cleared_build_token"] = None
            with cls._map_lock:
                cls._cleared_build_tokens.pop(cls._canonical_sid(sid), None)
            st["rebuild_cancelled"] = False
            st["rebuild_error"] = None
            st["is_building_rag"] = True
            st["rebuild_start_time"] = build.started_at
            cls._mark_dirty_locked(
                st,
                {
                    "build_state",
                    "rebuild_cancelled",
                    "rebuild_error",
                    "is_building_rag",
                    "rebuild_start_time",
                },
            )
            return copy.copy(build)

    @classmethod
    def update_build_state(
        cls,
        event: BuildEvent,
        session_id: str | None = None,
        status_text: str | None = None,
        build_token: str | None = None,
    ) -> BuildState | None:
        """빌드 이벤트를 반영한다 (3B: 평탄 이중기록 폐지).

        ``status_text`` 인자는 하위 호환용으로만 받고 무시한다.

        ``build_token``을 전달하면 호출자가 소유한 빌드와 현재 저장된 빌드가
        같은 경우에만 이벤트를 적용한다 (finalize 가드와 동일 계약). 오래된
        워커의 진행 이벤트가 새 빌드의 단계/진행률을 덮어쓰지 않는다.
        토큰이 없으면 기존 무검사 동작을 유지한다 (레거시 호출부 호환).
        """
        sid = cls._resolve_sid(session_id)
        with cls._session_lock_ctx(sid):
            st = cls._get_state(sid)
            build = st.get("build_state")
            if not isinstance(build, BuildState):
                return None
            if build_token is not None and build.build_token != build_token:
                return copy.copy(build)
            # A user's cancel request sets the flag even without a build token:
            # rebuild_cancelled is user-facing and independent of the build
            # phase. The terminal phase transition itself still requires
            # finalize_build_state (DONE/ERROR without a token remain blocked).
            if build_token is None and event.phase == BuildPhase.CANCELLED:
                st["rebuild_cancelled"] = True
                cls._mark_dirty_locked(st, {"rebuild_cancelled"})
                return copy.copy(build)
            # No token = no authority to modify a live build. Without a token
            # we cannot verify the caller owns the current build, so a stale
            # worker must not be able to overwrite another worker's progress
            # (round-16 identity guard). Non-terminal events without a token
            # are ignored; only finalize_build_state may store terminal states.
            if build_token is None:
                return copy.copy(build)
            if is_terminal(event.phase):
                return copy.copy(build)
            apply_event(build, event)
            _ = status_text
            # The cancel flag is a user request. Recomputing it from a progress
            # event makes the worker miss the request at its next check.
            if build.phase == BuildPhase.CANCELLED:
                st["rebuild_cancelled"] = True
            st["is_building_rag"] = build.phase in (
                BuildPhase.PREPARING,
                BuildPhase.EXTRACTING,
                BuildPhase.CHUNKING,
                BuildPhase.INDEXING,
                BuildPhase.REGISTERING,
            )
            dirty = {"build_state", "rebuild_cancelled", "is_building_rag"}
            if build.phase == BuildPhase.ERROR and build.error:
                st["rebuild_error"] = build.error
                st["pdf_processing_error"] = build.error
                dirty.update({"rebuild_error", "pdf_processing_error"})
            cls._mark_dirty_locked(st, dirty)
            return copy.copy(build)

    @classmethod
    def finalize_build_state(
        cls,
        build: BuildState,
        session_id: str | None = None,
    ) -> BuildState:
        """터미널 전이 완료/실패/취소를 저장한다 (3B: 평탄 이중기록 폐지)."""
        sid = cls._resolve_sid(session_id)
        with cls._session_lock_ctx(sid):
            st = cls._get_state(sid)
            # Terminal transitions are sticky, as in apply_event/fail_build/
            # cancel_build. A late completion or cancellation built from an
            # older snapshot must not overwrite the outcome already stored.
            current = st.get("build_state")
            if current is None:
                # No build owns this session (reset/clear already ran).
                # A late finalize built from an older snapshot must not
                # resurrect it — same contract as the stale guards below,
                # applied to the empty slot instead of a replaced build.
                return copy.copy(build)
            # No identity exemption: a caller holding the live stored object
            # (planted directly, or leaked by an older get path) must not skip
            # the sticky-terminal/token guards by passing that same object.
            if isinstance(current, BuildState):
                if is_terminal(current.phase):
                    return copy.copy(current)
                if not is_terminal(build.phase):
                    # Only terminal transitions may be stored through
                    # finalize. A non-terminal snapshot would regress the
                    # live build and clear is_building_rag while it runs.
                    return copy.copy(current)
                if (
                    build.attempt != current.attempt
                    or build.started_at != current.started_at
                    or build.file_name != current.file_name
                    or build.file_hash != current.file_hash
                    or build.build_token != current.build_token
                ):
                    return copy.copy(current)
            # 호출자가 보유한 참조와 SSoT를 분리한다 (init/update와 동일 계약).
            stored = copy.copy(build)
            st["build_state"] = stored
            st["rebuild_cancelled"] = stored.phase == BuildPhase.CANCELLED
            st["is_building_rag"] = False
            dirty = {"build_state", "rebuild_cancelled", "is_building_rag"}
            if stored.phase == BuildPhase.ERROR and stored.error:
                st["rebuild_error"] = stored.error
                st["pdf_processing_error"] = stored.error
                dirty.update({"rebuild_error", "pdf_processing_error"})
            cls._mark_dirty_locked(st, dirty)
            return copy.copy(stored)

    @classmethod
    def reset_build_state(cls, session_id: str | None = None) -> None:
        """빌드 상태를 초기화한다 (새 파일 업로드 경로와 동일 효과)."""
        sid = cls._resolve_sid(session_id)
        with cls._session_lock_ctx(sid):
            st = cls._get_state(sid)
            current = st.get("build_state")
            if isinstance(current, BuildState):
                # Remember the cleared build so a late generic set() with
                # that exact snapshot cannot resurrect the empty slot.
                st["_cleared_build_token"] = current.build_token
                cls._remember_cleared_build_token(sid, current.build_token)
            st["build_state"] = None
            cls._mark_dirty_locked(st, {"build_state"})

    @classmethod
    def safe_remove_file(cls, path: str, max_retries: int = 3):
        """[Windows 대응] 지수 백오프를 사용한 안전한 파일 삭제"""

        def _remove() -> bool:
            if os.path.exists(path):
                os.remove(path)
                logger.info(f"[SESSION] [CLEANUP] 파일 삭제 완료: {path}")
            return True

        try:
            # R12: 인라인 백오프 루프를 common/retry.py 의 retry_with_backoff
            # (동기 time.sleep 경로) 로 위임. 숫자(0.5*2**attempt)와 재시도
            # 대상(PermissionError)을 정확히 보존한다. sync 컨텍스트에서 호출되므로
            # 블로킹 time.sleep 을 유지한다.
            return retry_with_backoff(
                _remove,
                max_retries=max_retries,
                base_delay=0.5,
                backoff=2.0,
                retry_on=(OSError, PermissionError),
            )
        except OSError:
            logger.warning(f"[SESSION] [CLEANUP] 파일 삭제 최종 실패 (잠금): {path}")
            return False

    @classmethod
    def _delete_session_locked(
        cls,
        session_id: str,
        pdf_path: str | None = None,
        mirror_keys_out: MutableSet[str] | None = None,
    ) -> str | None:
        """_map_lock 보유 상태에서 세션을 정리합니다.

        호출자가 _map_lock과 해당 세션 락을 이미 잡고 있어야 하며, 이 메서드는
        락을 획득하지 않습니다. 무거운 참조 해제, 세션 딕셔너리/락 제거, 그래프 체크포인터
        thread 정리를 수행합니다. 물리적 PDF 파일 삭제는 락 외부에서 처리하도록
        pdf_path를 반환합니다(호출자가 락 해제 후 삭제).
        """
        session_id = cls._canonical_sid(session_id)
        if session_id not in cls._fallback_sessions:
            return None
        state = cls._fallback_sessions[session_id]

        # 물리적 파일 경로만 수집(실제 삭제는 락 해제 후). 호출자가 이미 pdf_path를
        # 넘겼으면(퇴출 경로) 그 값을 우선 사용한다.
        if pdf_path is None:
            pdf_path = state.get("pdf_file_path")
            if pdf_path and state.get("pdf_library_path") == pdf_path:
                pdf_path = (
                    None  # PDF 라이브러리 파일은 보존 정책으로 관리 (세션 정리와 분리)
                )

        # 무거운 객체 명시적 참조 해제 (메모리 누수 방지)
        heavy_keys = [
            "rag_engine",
            "llm",
            "embedder",
            "active_faiss_retriever",
            "active_bm25_retriever",
        ]
        for k in heavy_keys:
            if k in state:
                state[k] = None

        # tombstone은 state와 함께 사라진다. 미러 키는 호출자가 락을 해제한
        # 뒤에 정리한다 (어댑터 호출은 락 구간 밖에서만 허용).
        if mirror_keys_out is not None:
            candidates = set(state) | set(state.get("_deleted_keys", ()))
            for k in candidates:
                if not k.startswith("_"):
                    mirror_keys_out.add(k)

        del cls._fallback_sessions[session_id]
        # 삭제는 수명주기 종료다: 세션 id가 재생성돼도 이전 세대 워커가
        # 통과하지 못하도록 세대를 전진시킨다 (_map_lock 보유 중).
        cls._bump_session_generation_locked(session_id)

        # The lock registry entry is dropped by the CALLER after it
        # releases the session lock (round-11 pin): popping it here, while
        # this thread still holds the lock, let a concurrent writer fetch
        # a fresh lock and resurrect the session mid-delete.

        logger.info(f"[SESSION] 세션 삭제 완료: {session_id}")

        # R1a-02/R1b-02: 그래프 체크포인터(InMemorySaver)의 해당 thread도 함께 제거해
        # 세션 삭제 후에도 체크포인트가 메모리에 잔존하는 누수를 차단한다.
        # thread_id는 pipeline_builder에서 session_id와 동일하게 주입된다.
        try:
            from core.graph.graph_builder import delete_graph_thread

            delete_graph_thread(session_id)
        except Exception as e:
            logger.warning(f"[SESSION] 체크포인터 thread 정리 실패 ({session_id}): {e}")

        # T1: 같은 thread_id의 speculative generate orphan도 함께 정리한다.
        # 세션이 generate 경로를 마치기 전에 버려지면 해당 항목이 레지스트리에
        # 영구 잔존한다 (TTL이 최후 방어선, 세션 삭제가 1차 정리).
        try:
            from core.graph._speculative_gen import delete_spec_thread

            delete_spec_thread(session_id)
        except Exception as e:
            logger.warning(
                f"[SESSION] speculative thread 정리 실패 ({session_id}): {e}"
            )

        # 다른 활성 세션이 동일한 pdf_path를 참조 중인지 검사
        if pdf_path:
            remaining_paths = [
                s.get("pdf_file_path")
                for sid, s in cls._fallback_sessions.items()
                if sid != session_id
            ]
            if pdf_path in remaining_paths:
                logger.info(
                    f"[SESSION] 다른 세션에서 참조 중이므로 파일 삭제 스킵: {pdf_path}"
                )
                pdf_path = None

        # 물리적 PDF 삭제는 호출자가 락 해제 후 수행하도록 경로만 반환.
        return pdf_path

    @classmethod
    def _clear_ui_mirror(cls, keys: MutableSet[str]) -> None:
        """Remove mirrored keys after all session locks have been released."""
        delete_fn = getattr(cls._ui_sync, "delete", None) if cls._ui_sync else None
        if not callable(delete_fn):
            return
        for key in keys:
            with contextlib.suppress(Exception):
                delete_fn(key)

    @classmethod
    def session_exists(cls, session_id: str) -> bool:
        """Return whether the session already exists, without creating it."""
        session_id = cls._canonical_sid(session_id)
        with cls._map_lock:
            return session_id in cls._fallback_sessions

    @classmethod
    def delete_session(
        cls, session_id: str, *, max_idle_seconds: int | None = None
    ) -> bool:
        """세션을 삭제하고 무거운 객체의 참조를 명시적으로 해제합니다.

        물리적 파일 삭제는 _map_lock 밖에서 수행하여, Windows 파일 락
        백오프(sleep) 동안 전역 세션 접근이 블로킹되지 않도록 합니다.

        ``max_idle_seconds`` 가 주어지면(cleanup 전용) 락 보유 상태의 제거
        시점에 idle 여부를 재확인한다 — 스냅샷 이후 활성화된 세션을 지우지
        않는다 (round-1 interrogate pin). ``None`` 이면 무조건 삭제한다.
        """
        session_id = cls._canonical_sid(session_id)
        # 존재하지 않는 세션 삭제는 락을 만들지 않는다 (유령 락 누수 방지).
        with cls._map_lock:
            if session_id not in cls._fallback_sessions:
                return False
            # Mark in-flight deletion (round-11 pin): generic set() writers
            # arriving during the delete window must not resurrect it.
            cls._deleting_sessions.add(session_id)
        # 세션별 락을 먼저 잡아 진행 중인 기록이 상태 해체와 경합하지 않게 한다.
        # 락 순서는 항상 세션별 락 -> _map_lock 이다 (모듈 독스트링 계약).
        mirror_keys: MutableSet[str] = set()
        pdf_path: str | None = None
        deleted = False
        try:
            with cls._session_lock_ctx(session_id) as _held_lock, cls._map_lock:
                if (
                    max_idle_seconds is not None
                    and session_id in cls._fallback_sessions
                    and time.time()
                    - cls._fallback_sessions[session_id].get("last_accessed", 0)
                    <= max_idle_seconds
                ):
                    # Became active after the cleanup snapshot: keep the session.
                    pass
                elif session_id in cls._fallback_sessions:
                    deleted = True
                    state = cls._fallback_sessions[session_id]
                    # Remember the cleared build token outside the state dict
                    # (round-9 pin): reset_all_state recreates state under the
                    # same sid, and a late stale set() must not resurrect it.
                    # (_map_lock already held here — assign directly.)
                    _build = state.get("build_state")
                    if isinstance(_build, BuildState):
                        cls._cleared_build_tokens[session_id] = _build.build_token
                        while len(cls._cleared_build_tokens) > MAX_ACTIVE_SESSIONS * 4:
                            cls._cleared_build_tokens.pop(
                                next(iter(cls._cleared_build_tokens))
                            )

                    # 물리적 파일 경로만 수집 (실제 삭제는 락 해제 후)
                    pdf_path = state.get("pdf_file_path")
                    if pdf_path and state.get("pdf_library_path") == pdf_path:
                        pdf_path = None  # PDF 라이브러리 파일은 보존 정책으로 관리 (세션 정리와 분리)

                    # 락 보유 상태에서 무거운 참조/그래프 thread 정리 위임.
                    # _delete_session_locked이 세션 락 항목도 함께 제거한다.
                    pdf_path = cls._delete_session_locked(
                        session_id, pdf_path, mirror_keys_out=mirror_keys
                    )
                else:
                    # 동시 삭제됨: 락 항목 정리는 락 해제 후 아래에서 수행한다.
                    pass
            cls._drop_session_lock(session_id, _held_lock)
        finally:
            with cls._map_lock:
                cls._deleting_sessions.discard(session_id)
                if deleted:
                    # Tombstone the sid so late set()/add_message() cannot
                    # resurrect a terminally deleted session (round-15).
                    cls._deleted_session_tombstones.add(session_id)
                    while (
                        len(cls._deleted_session_tombstones) > MAX_ACTIVE_SESSIONS * 4
                    ):
                        cls._deleted_session_tombstones.pop()
        cls._clear_ui_mirror(mirror_keys)
        # 물리적 PDF 삭제는 _map_lock 밖에서 수행하여, Windows 파일 락
        # 백오프(sleep) 동안 전역 세션 접근이 블로킹되지 않도록 합니다.
        if pdf_path:
            cls.safe_remove_file(pdf_path)
        return deleted

    @classmethod
    def cleanup_expired_sessions(cls, max_idle_seconds: int = 3600):
        """만료된 세션을 찾아 제거합니다. (딕셔너리 순회 중 삭제 방지)"""
        now = time.time()

        with cls._map_lock:
            # 순회 중 딕셔너리 크기 변경을 막기 위해 키를 리스트로 복사
            expired_ids = [
                sid
                for sid, state in cls._fallback_sessions.items()
                if now - state.get("last_accessed", now) > max_idle_seconds
            ]

        if expired_ids:
            logger.info(
                f"[SYSTEM] [CLEANUP] {len(expired_ids)}개의 만료된 세션 정리 시작"
            )
            for sid in expired_ids:
                # Re-verify idleness at removal time under the session lock
                # (inside delete_session), not just at snapshot time.
                cls.delete_session(sid, max_idle_seconds=max_idle_seconds)

    @classmethod
    def get_stats(cls) -> dict[str, Any]:
        with cls._map_lock:
            return {
                "active_sessions": len(cls._fallback_sessions),
                "total_messages": sum(
                    len(s.get("messages", [])) for s in cls._fallback_sessions.values()
                ),
            }

    @classmethod
    def get_active_file_hashes(cls) -> Set[str]:
        """현재 활성 세션들이 참조 중인 문서 해시 집합을 반환합니다."""
        with cls._map_lock:
            active: set[str] = set()
            for state in cls._fallback_sessions.values():
                file_hash = state.get("file_hash")
                if isinstance(file_hash, str) and file_hash:
                    active.add(file_hash)
            return active

    @classmethod
    def get_all_pdf_paths(cls) -> list[str]:
        """모든 활성 세션이 참조하는 임시 PDF 경로를 반환합니다. (종료/GC용)

        활성 문서(``pdf_file_path``)뿐 아니라 ``doc_pool``의 비활성 항목
        경로도 포함한다 — 고아 업로드 스위프/이전 업로드 정리가 풀에 대기한
        문서의 파일을 삭제하면 문서 전환 시 파일이 없어지므로, 참조 판정의
        단일 진원인 이 메서드가 풀 경로를 함께 보호해야 한다.
        """
        paths: list[str] = []
        with cls._map_lock:
            for state in cls._fallback_sessions.values():
                path = state.get("pdf_file_path")
                if path:
                    paths.append(path)
                pool = state.get("doc_pool")
                if isinstance(pool, dict):
                    for entry in pool.values():
                        if isinstance(entry, dict):
                            pooled = entry.get("pdf_path")
                            if pooled:
                                paths.append(pooled)
        return paths
