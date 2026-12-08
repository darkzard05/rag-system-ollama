"""Build-state write guards on the generic/finalize paths.

Behavior under test, through the public SessionManager API:
finalize only accepts terminal snapshots, the generic set() path
rejects foreign-token snapshots over a live build and refuses to
resurrect a cleared build slot, and error keys written by finalize
reach the UI mirror on the next sync.
"""

from types import SimpleNamespace
from unittest.mock import patch

from core.build_state import BuildEvent, BuildPhase, fail_build, initial_build_state
from core.session import SessionManager


class _FakeUiSync:
    def __init__(self) -> None:
        self.store: dict[str, object] = {}

    def write(self, key: str, val: object) -> None:
        self.store[key] = val

    def read(self, key: str, default: object = None) -> object:
        return self.store.get(key, default)

    def delete(self, key: str) -> None:
        self.store.pop(key, None)


def _fresh(sid: str) -> None:
    SessionManager.reset()
    SessionManager.init_session(sid)


def test_finalize_rejects_non_terminal_snapshot() -> None:
    sid = "guard_finalize_nonterminal"
    _fresh(sid)
    live = SessionManager.init_build_state("doc.pdf", "hash1", session_id=sid)
    SessionManager.update_build_state(
        BuildEvent(BuildPhase.INDEXING, 90),
        session_id=sid,
        build_token=live.build_token,
    )

    snap = SessionManager.get_build_state(session_id=sid)
    assert snap is not None
    snap.pct = 10
    SessionManager.finalize_build_state(snap, session_id=sid)

    stored = SessionManager.get_build_state(session_id=sid)
    assert stored is not None
    assert stored.phase == BuildPhase.INDEXING
    assert stored.pct == 90
    assert SessionManager.get("is_building_rag", session_id=sid) is True


def test_set_rejects_foreign_non_terminal_snapshot_over_live_build() -> None:
    sid = "guard_set_foreign_live"
    _fresh(sid)
    old = SessionManager.init_build_state("old.pdf", "hashOld", session_id=sid)
    SessionManager.update_build_state(
        BuildEvent(BuildPhase.REGISTERING, 95),
        session_id=sid,
        build_token=old.build_token,
    )
    new = SessionManager.init_build_state("new.pdf", "hashNew", session_id=sid)
    SessionManager.update_build_state(
        BuildEvent(BuildPhase.CHUNKING, 50),
        session_id=sid,
        build_token=new.build_token,
    )

    SessionManager.set("build_state", old, session_id=sid)

    stored = SessionManager.get_build_state(session_id=sid)
    assert stored is not None
    assert stored.build_token == new.build_token
    assert stored.phase == BuildPhase.CHUNKING
    assert stored.pct == 50


def test_set_cannot_resurrect_cleared_build_slot() -> None:
    sid = "guard_set_resurrect"
    _fresh(sid)
    live = SessionManager.init_build_state("doc.pdf", "hash1", session_id=sid)
    SessionManager.reset_build_state(session_id=sid)

    SessionManager.set("build_state", live, session_id=sid)

    assert SessionManager.get_build_state(session_id=sid) is None


def test_set_none_clear_then_stale_snapshot_stays_rejected() -> None:
    sid = "guard_set_none_resurrect"
    _fresh(sid)
    live = SessionManager.init_build_state("doc.pdf", "hash1", session_id=sid)
    SessionManager.set("build_state", None, session_id=sid)

    SessionManager.set("build_state", live, session_id=sid)

    assert SessionManager.get_build_state(session_id=sid) is None


def test_finalize_error_keys_reach_ui_mirror_on_sync() -> None:
    sid = "guard_finalize_dirty"
    _fresh(sid)
    fake = _FakeUiSync()
    with (
        patch.object(SessionManager, "_ui_sync", fake),
        patch.object(SessionManager, "_is_streamlit_running", return_value=True),
        patch(
            "streamlit.runtime.scriptrunner.get_script_run_ctx",
            return_value=SimpleNamespace(session_id="t"),
        ),
    ):
        SessionManager.init_build_state("doc.pdf", "hash1", session_id=sid)
        SessionManager.sync_to_streamlit(session_id=sid)

        current = SessionManager.get_build_state(session_id=sid)
        assert current is not None
        SessionManager.finalize_build_state(
            fail_build(current, "boom-error"), session_id=sid
        )
        SessionManager.sync_to_streamlit(session_id=sid)

    assert fake.store.get("rebuild_error") == "boom-error"
    assert fake.store.get("pdf_processing_error") == "boom-error"


def test_set_still_plants_build_on_empty_slot_and_copies() -> None:
    sid = "guard_set_plant"
    _fresh(sid)
    build = initial_build_state("doc.pdf", "hash1")

    SessionManager.set("build_state", build, session_id=sid)
    build.pct = 77

    stored = SessionManager.get_build_state(session_id=sid)
    assert stored is not None
    assert stored.pct == 0
