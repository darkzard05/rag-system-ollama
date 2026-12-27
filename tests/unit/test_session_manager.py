import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from core.session.manager import (
    MAX_MESSAGE_HISTORY,
    SessionManager,
)


@pytest.fixture(autouse=True)
def reset_session_manager():
    SessionManager.reset()
    yield
    SessionManager.reset()


class _FakeUiSync:
    """UI-sync adapter backed by a plain dict (stands in for StreamlitSessionSync)."""

    def __init__(self, store: dict) -> None:
        self.store = store
        self.writes: list[tuple[str, object]] = []

    def write(self, key: str, val: object) -> None:
        self.store[key] = val
        self.writes.append((key, val))

    def read(self, key: str, default: object = None) -> object:
        return self.store.get(key, default)

    def delete(self, key: str) -> None:
        self.store.pop(key, None)


def _patch_sync_deps(st_dict):
    """Return combined patchers for sync_to_streamlit testing.

    The streamlit dependency was refactored out of core: UI writes now go
    through a pluggable adapter installed via ``SessionManager.set_ui_sync``
    (see core.session.manager / ui.session_sync). We install a fake adapter
    whose backing store is ``st_dict``, and force ``_is_streamlit_running`` so
    that ``get``/``sync_to_streamlit`` route to the adapter.
    """
    adapter = _FakeUiSync(st_dict)
    return (
        patch.object(SessionManager, "_ui_sync", adapter),
        patch.object(SessionManager, "_is_streamlit_running", return_value=True),
        patch(
            "streamlit.runtime.scriptrunner.get_script_run_ctx",
            return_value=SimpleNamespace(session_id="t"),
        ),
    )


# --- Basic CRUD Tests ---


def test_basic_set_get_delete():
    sid = "test_sid"
    SessionManager.init_session(sid)

    SessionManager.set("key1", "value1", session_id=sid)
    assert SessionManager.get("key1", session_id=sid) == "value1"

    SessionManager.set("key2", 123, session_id=sid)
    assert SessionManager.get("key2", session_id=sid) == 123

    SessionManager.delete("key1", session_id=sid)
    assert SessionManager.get("key1", session_id=sid) is None
    assert SessionManager.get("key2", session_id=sid) == 123


def test_session_isolation():
    sid1 = "sid1"
    sid2 = "sid2"
    SessionManager.init_session(sid1)
    SessionManager.init_session(sid2)

    SessionManager.set("shared_key", "val1", session_id=sid1)
    SessionManager.set("shared_key", "val2", session_id=sid2)

    assert SessionManager.get("shared_key", session_id=sid1) == "val1"
    assert SessionManager.get("shared_key", session_id=sid2) == "val2"


def test_doc_pool_isolation_across_sessions():
    """Regression: doc_pool must not be a shared mutable across sessions."""
    SessionManager.init_session("pool_a")
    SessionManager.init_session("pool_b")

    state_a = SessionManager._get_state("pool_a")
    state_b = SessionManager._get_state("pool_b")
    assert state_a["doc_pool"] is not state_b["doc_pool"]
    assert state_a["doc_pool"] is not SessionManager.DEFAULT_SESSION_STATE["doc_pool"]

    state_a["doc_pool"]["evil"] = "x"
    assert state_b["doc_pool"] == {}
    assert SessionManager.DEFAULT_SESSION_STATE["doc_pool"] == {}


def test_delete_leaves_tombstone_consumed_by_sync():
    """Regression: delete()는 dirty 누수 없이 UI 미러까지 삭제 전파."""
    sid = "del_sync_sid"
    SessionManager.init_session(sid)

    st_state: dict = {}
    p1, p2, p3 = _patch_sync_deps(st_state)
    with p1, p2, p3:
        SessionManager.set("k1", "v1", session_id=sid)
        SessionManager.sync_to_streamlit(session_id=sid)
        assert st_state.get("k1") == "v1"

        SessionManager.delete("k1", session_id=sid)
        # dirty에는 남지 않고 tombstone에만 남는다 (누수 방지)
        state = SessionManager._fallback_sessions[sid]
        assert "k1" not in state["_dirty_keys"]
        assert "k1" in state["_deleted_keys"]
        assert SessionManager.has_pending_ui_sync(sid) is True

        SessionManager.sync_to_streamlit(session_id=sid)
        assert "k1" not in st_state
        assert SessionManager.has_pending_ui_sync(sid) is False


def test_set_after_delete_resurrects_key():
    """삭제 후 set하면 tombstone이 제거되어 미러에 값이 다시 기록된다."""
    sid = "del_resurrect_sid"
    SessionManager.init_session(sid)

    st_state: dict = {}
    p1, p2, p3 = _patch_sync_deps(st_state)
    with p1, p2, p3:
        SessionManager.set("k2", "v1", session_id=sid)
        SessionManager.delete("k2", session_id=sid)
        SessionManager.set("k2", "v2", session_id=sid)

        state = SessionManager._fallback_sessions[sid]
        assert "k2" not in state["_deleted_keys"]

        SessionManager.sync_to_streamlit(session_id=sid)
        assert st_state.get("k2") == "v2"
        assert SessionManager.has_pending_ui_sync(sid) is False


def test_key_scoped_sync_leaves_other_tombstones_intact():
    """A sync for key b must not consume or deliver the tombstone for key a."""
    sid = "scoped_tombstone_sid"
    SessionManager.init_session(sid)

    st_state: dict = {}
    p1, p2, p3 = _patch_sync_deps(st_state)
    with p1, p2, p3:
        SessionManager.set("a", "v1", session_id=sid)
        SessionManager.sync_to_streamlit(session_id=sid)
        SessionManager.set("b", "v2", session_id=sid)
        SessionManager.sync_to_streamlit(session_id=sid)
        SessionManager.delete("a", session_id=sid)

        state = SessionManager._fallback_sessions[sid]
        assert "a" in state["_deleted_keys"]

        SessionManager.sync_to_streamlit(session_id=sid, key="b")

        assert "a" in state["_deleted_keys"]
        assert "a" in st_state
        assert SessionManager.has_pending_ui_sync(sid) is True


# --- Streamlit Synchronization Tests ---


def test_sync_to_streamlit_copy():
    sid = "sync_sid"
    SessionManager.init_session(sid)

    st_session_state = {}
    p1, p2, p3 = _patch_sync_deps(st_session_state)

    with p1, p2, p3:
        SessionManager.set("messages", [1, 2, 3], session_id=sid)
        SessionManager.sync_to_streamlit(session_id=sid)

    assert "messages" in st_session_state
    assert st_session_state["messages"] == [1, 2, 3]

    test_list = [1, 2, 3]
    test_list.append(4)
    assert st_session_state["messages"] == [1, 2, 3]


def test_dirty_key_tracking():
    sid = "test_session"
    SessionManager.set_session_id(sid)

    st_state = {}
    p1, p2, p3 = _patch_sync_deps(st_state)

    with p1, p2, p3:
        state = SessionManager._get_state(sid)
        assert len(state["_dirty_keys"]) > 0

        SessionManager.set("key1", "value1", session_id=sid)
        assert "key1" in state["_dirty_keys"]

        SessionManager.sync_to_streamlit(session_id=sid)

    assert st_state["key1"] == "value1"
    assert len(state["_dirty_keys"]) == 0


def test_partial_sync():
    sid = "test_session"
    SessionManager.set_session_id(sid)

    st_state = {}
    p1, p2, p3 = _patch_sync_deps(st_state)

    with p1, p2, p3:
        SessionManager.set("key1", "value1", session_id=sid)
        SessionManager.set("key2", "value2", session_id=sid)

        SessionManager.sync_to_streamlit(session_id=sid)

        assert st_state["key1"] == "value1"
        assert st_state["key2"] == "value2"

        SessionManager.set("key1", "new_value1", session_id=sid)
        state = SessionManager._get_state(sid)
        assert "key1" in state["_dirty_keys"]
        assert "key2" not in state["_dirty_keys"]

        SessionManager.sync_to_streamlit(session_id=sid)

        assert st_state.get("key1") == "new_value1"
        assert st_state.get("key2") == "value2"
        assert len(state["_dirty_keys"]) == 0


def test_heavy_backend_keys_are_not_mirrored_to_ui():
    """Regression: heavy backend runtime objects must stay out of st.session_state.

    FAISS/BM25 retrievers, the compiled LangGraph, LLM and embedder clients are
    stored in the SSoT only. Mirroring them into ``st.session_state`` clones
    hundreds of MB per browser session. They must be skipped by
    ``sync_to_streamlit`` while their dirty markers are still consumed (no
    permanent ``_dirty_keys`` residue).
    """
    sid = "heavy_key_sid"
    SessionManager.init_session(sid)

    st_state: dict = {}
    p1, p2, p3 = _patch_sync_deps(st_state)
    with p1, p2, p3:
        for key in SessionManager._NON_UI_SYNC_KEYS:
            SessionManager.set(key, object(), session_id=sid)
        SessionManager.set("messages", ["kept"], session_id=sid)

        SessionManager.sync_to_streamlit(session_id=sid)

        for key in SessionManager._NON_UI_SYNC_KEYS:
            assert key not in st_state, f"{key} leaked into st.session_state"
        assert st_state.get("messages") == ["kept"]

        # SSoT remains authoritative for the skipped keys.
        assert SessionManager.get("llm", session_id=sid) is not None

        # Dirty markers consumed even though values were not mirrored.
        assert SessionManager.has_pending_ui_sync(sid) is False


def test_get_messages_returns_copy_not_shared_reference():
    """Regression: get_messages() must return a copy, not the live stored list.

    Previously get/get_messages returned the actual list reference held by
    session state. A background add_message mutating that list in-place while
    the UI thread iterated the returned reference caused
    RuntimeError('list changed size during iteration'). Returning a copy gives
    the caller an isolated snapshot.
    """
    sid = "copy_sid"
    SessionManager.init_session(sid)
    for i in range(3):
        SessionManager.add_message("user", f"m{i}", session_id=sid)

    snapshot = SessionManager.get_messages(session_id=sid)
    assert isinstance(snapshot, list)
    assert len(snapshot) == 3

    # Mutating the returned snapshot must NOT affect stored state.
    snapshot.append({"role": "user", "content": "injected"})
    stored = SessionManager.get_messages(session_id=sid)
    assert len(stored) == 3, "stored messages leaked via external mutation"

    # The distinct object identity proves isolation.
    assert snapshot is not stored


def test_get_messages_nested_mutation_does_not_leak():
    """Mutating a returned message dict must not rewrite stored state.

    The list copy alone left each message dict aliased, so a caller editing
    ``snapshot[0]["content"]`` (or injecting keys) outside the session lock
    silently changed the stored conversation.
    """
    sid = "copy_nested_sid"
    SessionManager.init_session(sid)
    SessionManager.add_message("user", "hello", session_id=sid)

    snapshot = SessionManager.get_messages(session_id=sid)
    snapshot[0]["content"] = "MUTATED"
    snapshot[0]["injected"] = True

    stored = SessionManager.get_messages(session_id=sid)
    assert stored[0]["content"] == "hello"
    assert "injected" not in stored[0]


def test_get_messages_citation_dicts_do_not_leak():
    """Plain dicts inside a message's list values (citations) are copied too."""
    sid = "copy_citations_sid"
    SessionManager.init_session(sid)
    SessionManager.set(
        "messages",
        [{"role": "assistant", "citations": [{"doc_id": "d1", "page": 3}]}],
        session_id=sid,
    )

    snapshot = SessionManager.get_messages(session_id=sid)
    snapshot[0]["citations"][0]["page"] = 999

    stored = SessionManager.get_messages(session_id=sid)
    assert stored[0]["citations"][0]["page"] == 3


def test_set_copies_plain_containers_on_write():
    """Mutating the handed container after set() must not rewrite stored state."""
    sid = "copy_on_write_sid"
    SessionManager.init_session(sid)
    handed = ["a"]
    SessionManager.set("probe_list", handed, session_id=sid)
    handed.append("mutated-after-set")

    assert SessionManager.get("probe_list", session_id=sid) == ["a"]


# --- Lifecycle & Utility Tests ---


def test_cleanup_expired_sessions():
    sid_old = "old_sid"
    sid_new = "new_sid"

    SessionManager.init_session(sid_old)
    SessionManager.init_session(sid_new)

    now = time.time()
    SessionManager._fallback_sessions[sid_old]["last_accessed"] = now - 5000
    SessionManager._fallback_sessions[sid_new]["last_accessed"] = now

    SessionManager.cleanup_expired_sessions(max_idle_seconds=3600)

    assert sid_old not in SessionManager._fallback_sessions
    assert sid_new in SessionManager._fallback_sessions


def test_evict_stuck_generating_session_frees_graph_thread():
    """Evicting a stuck (stale + generating) session must free its graph thread.

    Regression: a broken generation left ``is_generating_answer`` stuck True
    while ``last_accessed`` was not refreshed. Such sessions must be evicted and
    their LangGraph checkpoint thread (keyed by session_id) released, otherwise
    memory leaks for every dead stream.
    """
    stuck = "stuck_sid"
    fresh = "fresh_sid"

    SessionManager.init_session(stuck)
    SessionManager.init_session(fresh)

    now = time.time()
    SessionManager._fallback_sessions[stuck]["is_generating_answer"] = True
    SessionManager._fallback_sessions[stuck]["last_accessed"] = now - (
        SessionManager.MAX_GENERATION_SECONDS + 100
    )
    SessionManager._fallback_sessions[fresh]["is_generating_answer"] = False
    SessionManager._fallback_sessions[fresh]["last_accessed"] = now

    with patch("core.graph.graph_builder.delete_graph_thread") as mock_del_thread:
        SessionManager._evict_oldest_session_locked()

    assert stuck not in SessionManager._fallback_sessions
    assert fresh in SessionManager._fallback_sessions
    mock_del_thread.assert_called_once_with(stuck)


def test_evict_protects_healthy_generating_session():
    """A live (fresh) generation must never be killed; only idle sessions evict.

    ``_evict_oldest_session_locked`` picks the session with the smallest
    ``last_accessed``. The idle session is oldest, so it is evicted while the
    actively streaming session (fresh ``last_accessed``) stays untouched.
    """
    gen = "gen_sid"
    idle = "idle_sid"

    SessionManager.init_session(gen)
    SessionManager.init_session(idle)

    now = time.time()
    SessionManager._fallback_sessions[gen]["is_generating_answer"] = True
    SessionManager._fallback_sessions[gen]["last_accessed"] = now
    SessionManager._fallback_sessions[idle]["is_generating_answer"] = False
    SessionManager._fallback_sessions[idle]["last_accessed"] = now - 5000

    SessionManager._evict_oldest_session_locked()

    assert gen in SessionManager._fallback_sessions
    assert idle not in SessionManager._fallback_sessions


def test_evict_no_deadlock_lock_held():
    """Eviction must complete without deadlock while ``_map_lock`` is held.

    The real caller invokes ``_evict_oldest_session_locked`` already holding
    ``_map_lock``; if it re-acquires the same non-reentrant lock it would
    deadlock. This test exercises that exact call shape.
    """
    SessionManager.init_session("default")
    SessionManager.init_session("stuck")

    now = time.time()
    SessionManager._fallback_sessions["stuck"]["is_generating_answer"] = True
    SessionManager._fallback_sessions["stuck"]["last_accessed"] = now - (
        SessionManager.MAX_GENERATION_SECONDS + 100
    )

    with SessionManager._map_lock:
        SessionManager._evict_oldest_session_locked()

    assert "stuck" not in SessionManager._fallback_sessions
    assert "default" in SessionManager._fallback_sessions


# --- Error Handling & Edge Cases ---


@patch("os.path.exists")
def test_safe_remove_file_retry(mock_exists):
    mock_exists.side_effect = [False, True]

    result = SessionManager.safe_remove_file("/fake/path.pdf")
    assert result is True


def test_add_message_limit():
    SessionManager.init_session()
    sid = SessionManager.get_session_id()

    for i in range(MAX_MESSAGE_HISTORY + 5):
        SessionManager.add_message("user", str(i), session_id=sid)

    msgs = SessionManager.get("messages", session_id=sid)
    assert len(msgs) == MAX_MESSAGE_HISTORY
    assert msgs[0]["content"] == "5"


# --- Multi-Session Tests ---


@pytest.mark.parametrize(
    "sid", ["sid_a", "sid_b", "sid_c"], ids=["session-A", "session-B", "session-C"]
)
def test_multiple_sessions_param(sid):
    SessionManager.init_session(sid)
    SessionManager.set("key", f"val_{sid}", session_id=sid)
    assert SessionManager.get("key", session_id=sid) == f"val_{sid}"


# --- Async Context Propagation Tests ---


def test_session_id_recovery_in_async():
    import asyncio

    sid = "async_test_session"
    SessionManager.set_session_id(sid)

    async def worker():
        return SessionManager.get_session_id()

    loop = asyncio.new_event_loop()
    try:
        loop.run_until_complete(worker())
    finally:
        loop.close()

    assert SessionManager.get_session_id() == sid


def test_session_id_context_loss():
    import asyncio

    async def main():
        original_sid = "main_context"
        SessionManager.set_session_id(original_sid)
        assert SessionManager.get_session_id() == original_sid

        await asyncio.sleep(0)
        current_sid = SessionManager.get_session_id()
        assert current_sid == original_sid, (
            f"Expected session ID to persist across await, got {current_sid}"
        )

    asyncio.run(main())


def test_session_isolation_async():
    import asyncio

    async def worker(name, expected_sid):
        for _ in range(5):
            current = SessionManager.get_session_id()
            assert current == expected_sid, (
                f"{name}: expected {expected_sid}, got {current}"
            )
            await asyncio.sleep(0.001)

    async def run_concurrent():
        SessionManager.set_session_id("user_A")
        task1 = asyncio.create_task(worker("user_A", "user_A"))

        SessionManager.set_session_id("user_B")
        task2 = asyncio.create_task(worker("user_B", "user_B"))

        await asyncio.gather(task1, task2)

    asyncio.run(run_concurrent())


# --- Thread-Safety Stress Tests ---


def test_thread_safe_global_state():
    SessionManager.reset()
    SessionManager.set_session_id("thread_test")
    errors = []
    iterations = 500

    def worker(tag, value):
        # 스레드별 키 네임스페이스: 두 스레드가 같은 키 공간을 공유하면
        # set->get 창 사이 다른 스레드의 쓰기가 끼어드는 것이 정상 인터리빙이라
        # (test race) 로드된 CI에서 오탐으로 실패한다. 각 스레드가 자기 쓰기만
        # 읽는 만큼, 동일 매니저·락·딕셔너리를 동시에 두드리는 stress 의미는 유지된다.
        for i in range(iterations):
            SessionManager.set(f"{tag}_key{i}", value)
            val = SessionManager.get(f"{tag}_key{i}")
            if val != value:
                errors.append(f"Expected {value}, got {val}")
                return

    thread1 = threading.Thread(target=worker, args=("t1", "value1"))
    thread2 = threading.Thread(target=worker, args=("t2", "value2"))

    thread1.start()
    thread2.start()
    thread1.join()
    thread2.join()

    assert not errors, f"Thread-safety violation detected: {errors}"
    SessionManager.reset()


# --- Add Message with Various Types ---


def test_add_message_with_types():
    """add_message는 다양한 content 타입을 수용해야 합니다."""
    SessionManager.init_session()
    sid = SessionManager.get_session_id()

    SessionManager.add_message("user", "string_msg")
    SessionManager.add_message("assistant", 123)  # type: ignore[arg-type]
    SessionManager.add_message("user", [1, 2, 3])  # type: ignore[arg-type]
    SessionManager.add_message("assistant", None)  # type: ignore[arg-type]

    messages = SessionManager.get("messages", session_id=sid)
    assert messages[0]["content"] == "string_msg"
    assert messages[1]["content"] == 123
    assert messages[2]["content"] == [1, 2, 3]
    assert messages[3]["content"] is None


# --- Reset State ---


def test_reset_conversation_clears_messages():
    SessionManager.init_session()
    sid = SessionManager.get_session_id()

    SessionManager.add_message("msg1", "user")
    SessionManager.add_message("msg2", "assistant")
    SessionManager.reset_conversation()

    messages = SessionManager.get("messages", session_id=sid)
    assert messages == []


def test_reset_conversation_clears_streaming_transients_but_keeps_document_state():
    SessionManager.init_session()
    sid = SessionManager.get_session_id()

    SessionManager.add_message("msg1", "user")
    SessionManager.set("active_stream_msg_id", "m-old", session_id=sid)
    SessionManager.set("generation_cancel", True, session_id=sid)
    SessionManager.set("streaming_buffer", "partial-", session_id=sid)
    SessionManager.set("rebuild_error", "boom", session_id=sid)
    SessionManager.set("pdf_processed", True, session_id=sid)

    SessionManager.reset_conversation()

    assert SessionManager.get("messages", session_id=sid) == []
    assert SessionManager.get("active_stream_msg_id", "", sid) == ""
    assert SessionManager.get("generation_cancel", False, sid) is False
    assert SessionManager.get("streaming_buffer", "", sid) == ""
    # Document/build state belongs to the kept document, not the conversation.
    assert SessionManager.get("rebuild_error", session_id=sid) == "boom"
    assert SessionManager.get("pdf_processed", session_id=sid) is True


def test_session_generation_bumps_on_reset_and_survives_recreate():
    SessionManager.init_session()
    sid = SessionManager.get_session_id()

    g0 = SessionManager.get_session_generation(sid)
    SessionManager.reset_all_state(sid)
    g1 = SessionManager.get_session_generation(sid)
    assert g1 == g0 + 1

    SessionManager.reset_conversation(sid)
    assert SessionManager.get_session_generation(sid) == g1 + 1


def test_delete_session_does_not_delete_shared_pdf_file(tmp_path: Path):
    SessionManager.reset()
    shared_pdf = tmp_path / "shared_doc.pdf"
    shared_pdf.write_bytes(b"%PDF-1.4 test payload")

    # 두 세션이 동일한 PDF 파일 경로를 공유
    SessionManager.init_session("session_1")
    SessionManager.set("pdf_file_path", str(shared_pdf), session_id="session_1")

    SessionManager.init_session("session_2")
    SessionManager.set("pdf_file_path", str(shared_pdf), session_id="session_2")

    # session_1 삭제
    SessionManager.delete_session("session_1")

    # session_2가 여전히 참조 중이므로 파일이 디스크에 반드시 생존해야 함
    assert shared_pdf.exists(), (
        "Shared PDF file was deleted while session_2 was still active!"
    )

    # session_2도 삭제하면 파일이 제거되어야 함
    SessionManager.delete_session("session_2")
    assert not shared_pdf.exists(), (
        "Shared PDF file was not deleted after all referencing sessions were removed!"
    )


def test_add_message_strips_coord_metadata():
    """SessionManager.add_message는 documents 내의 대용량 좌표 메타데이터(word_coords, page_coords)를 영속 적재 제거해야 합니다."""
    from langchain_core.documents import Document

    SessionManager.init_session()
    sid = SessionManager.get_session_id()

    fat_doc = Document(
        page_content="test content",
        metadata={
            "file_path": "C:/docs/report.pdf",
            "file_hash": "abc123",
            "page": 1,
            "word_coords": [(1.0, 2.0, 3.0, 4.0, "word")],
            "page_coords": {1: [(1.0, 2.0, 3.0, 4.0, "word")]},
            "coords": [(1.0, 2.0, 3.0, 4.0, "word")],
            "has_coordinates": True,
            "bbox": [0.0, 0.0, 100.0, 100.0],
        },
    )

    SessionManager.add_message(
        "assistant", "answer", documents=[fat_doc], session_id=sid
    )
    messages = SessionManager.get("messages", session_id=sid)
    stored_docs = messages[0]["documents"]
    meta = (
        stored_docs[0].metadata
        if hasattr(stored_docs[0], "metadata")
        else stored_docs[0].get("metadata", {})
    )

    assert "word_coords" not in meta
    assert "page_coords" not in meta
    assert "coords" not in meta
    assert meta.get("file_path") == "C:/docs/report.pdf"
    assert meta.get("file_hash") == "abc123"
    assert meta.get("page") == 1
    assert meta.get("has_coordinates") is True
    assert meta.get("bbox") == [0.0, 0.0, 100.0, 100.0]
