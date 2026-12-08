"""Engine cache reads must validate one consistent snapshot.

Behavior under test: a newer build committing between get_engine's
reads cannot make it return the previous build's engine validated
against the new session hash. get_many returns one lock-held snapshot
with copy-isolated values.
"""

from core.session import SessionManager
from cache.vector_cache import EngineCacheManager


class _FakeEngine:
    def __init__(self, bound: str) -> None:
        self.bound_hash = bound


def test_get_engine_never_validates_engine_against_other_build_hash() -> None:
    SessionManager.reset()
    sid = "torn-read-sid"
    old_engine = _FakeEngine("h1")
    SessionManager.set(session_id=sid, file_hash="h1")
    EngineCacheManager.set_engine(sid, old_engine, "h1")

    orig_get = SessionManager.get
    fired = {"done": False}

    def patched(cls, key, default=None, session_id=None, create=False):
        if key == "rag_engine_file_hash" and not fired["done"]:
            fired["done"] = True
            EngineCacheManager.set_engine(sid, _FakeEngine("h2"), "h2")
            SessionManager.set(session_id=sid, file_hash="h2")
        return orig_get(key, default, session_id=session_id, create=create)

    SessionManager.get = classmethod(patched)  # type: ignore[method-assign]
    try:
        got = EngineCacheManager.get_engine(sid)
    finally:
        SessionManager.get = orig_get  # type: ignore[method-assign]

    current = SessionManager.get("file_hash", session_id=sid)
    assert got is None or got.bound_hash == current


def test_get_many_returns_snapshot_with_copies() -> None:
    SessionManager.reset()
    sid = "get-many-sid"
    SessionManager.init_session(sid)
    SessionManager.set("items", [1, 2], session_id=sid)
    SessionManager.set("name", "x", session_id=sid)

    snap = SessionManager.get_many(["items", "name", "missing"], session_id=sid)
    assert snap == {"items": [1, 2], "name": "x"}

    snap["items"].append(3)
    assert SessionManager.get("items", session_id=sid) == [1, 2]
