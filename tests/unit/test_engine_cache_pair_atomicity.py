"""Engine cache pair writes must never tear across concurrent builds.

Behavior under test: when a late worker's engine write interleaves
with a newer build's write, the stored (rag_engine,
rag_engine_file_hash) pair stays consistent and get_engine() keeps
serving the newer engine instead of discarding it over a mixed pair.
"""

import threading

from cache.vector_cache import EngineCacheManager
from core.session import SessionManager

SID = "engine_pair_sid"


def test_set_engine_then_get_engine_serves_matching_hash() -> None:
    SessionManager.reset()
    SessionManager.init_session(SID)
    SessionManager.set("file_hash", "hash1", session_id=SID)
    engine = object()

    EngineCacheManager.set_engine(SID, engine, "hash1")
    assert EngineCacheManager.get_engine(SID) is engine

    SessionManager.set("file_hash", "hash2", session_id=SID)
    assert EngineCacheManager.get_engine(SID) is None


def test_interleaved_set_engine_keeps_newer_pair_consistent() -> None:
    SessionManager.reset()
    SessionManager.init_session(SID)
    SessionManager.set("file_hash", "hashNew", session_id=SID)
    engine_old = object()
    engine_new = object()

    real_set = SessionManager.set
    paused = threading.Event()
    release = threading.Event()
    state = {"paused_once": False}

    def pausing_set(key=None, value=None, session_id=None, **kwargs):
        real_set(key, value, session_id=session_id, **kwargs)
        if key == "rag_engine" and value is engine_old and not state["paused_once"]:
            state["paused_once"] = True
            paused.set()
            release.wait(timeout=10)

    worker = threading.Thread(
        target=lambda: EngineCacheManager.set_engine(SID, engine_old, "hashOld"),
        daemon=True,
    )
    SessionManager.set = classmethod(  # type: ignore[method-assign]
        lambda cls, *a, **kw: pausing_set(*a, **kw)
    )
    try:
        worker.start()
        # Give the old worker its chance to park mid-write; with an atomic
        # pair write it simply finishes first, which is also fine.
        paused.wait(timeout=2)
        SessionManager.set = real_set  # type: ignore[method-assign]
        EngineCacheManager.set_engine(SID, engine_new, "hashNew")
    finally:
        release.set()
        SessionManager.set = real_set  # type: ignore[method-assign]
        worker.join(timeout=10)

    assert not worker.is_alive()
    assert SessionManager.get("rag_engine", session_id=SID) is engine_new
    assert SessionManager.get("rag_engine_file_hash", session_id=SID) == "hashNew"
    assert EngineCacheManager.get_engine(SID) is engine_new
