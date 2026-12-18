"""P0: BuildState 단일 진실원천 계약 테스트 (순수 + 세션 이중기록)."""

from __future__ import annotations

import time

from core.build_state import (
    BuildEvent,
    BuildPhase,
    apply_event,
    cancel_build,
    complete_build,
    elapsed_sec,
    fail_build,
    initial_build_state,
    is_terminal,
)
from core.session import SessionManager


def test_initial_state_is_preparing() -> None:
    build = initial_build_state("doc.pdf", "hash1")
    assert build.phase == BuildPhase.PREPARING
    assert build.pct == 0
    assert build.file_name == "doc.pdf"
    assert build.started_at is not None
    assert not is_terminal(build.phase)


def test_apply_event_monotonic_guards_regression() -> None:
    build = initial_build_state("doc.pdf")
    apply_event(build, BuildEvent(BuildPhase.EXTRACTING, 25, "k", time.time()))
    assert (build.phase, build.pct) == (BuildPhase.EXTRACTING, 25)
    # 역행 pct는 무시된다
    apply_event(build, BuildEvent(BuildPhase.EXTRACTING, 10, "k", time.time()))
    assert build.pct == 25
    # 낮은 위상으로의 복귀는 pct가 올라도 무시된다 (늦은 워커 잔향)
    apply_event(build, BuildEvent(BuildPhase.EXTRACTING, 50, "k", time.time()))
    assert (build.phase, build.pct) == (BuildPhase.EXTRACTING, 50)
    apply_event(build, BuildEvent(BuildPhase.PREPARING, 60, "k", time.time()))
    assert (build.phase, build.pct) == (BuildPhase.EXTRACTING, 50)
    # 높은 위상이어도 pct 역행은 무시되고, 전진 이벤트는 적용된다
    apply_event(build, BuildEvent(BuildPhase.CHUNKING, 40, "k", time.time()))
    assert (build.phase, build.pct) == (BuildPhase.EXTRACTING, 50)
    apply_event(build, BuildEvent(BuildPhase.CHUNKING, 55, "k", time.time()))
    assert (build.phase, build.pct) == (BuildPhase.CHUNKING, 55)


def test_terminal_transitions_set_finished() -> None:
    build = initial_build_state("doc.pdf")
    complete_build(build, cache_used=True)
    assert build.phase == BuildPhase.DONE
    assert build.pct == 100
    assert build.cache_used is True
    assert build.finished_at is not None

    build2 = initial_build_state("doc.pdf")
    fail_build(build2, "boom")
    assert build2.phase == BuildPhase.ERROR
    assert build2.error == "boom"

    build3 = initial_build_state("doc.pdf")
    cancel_build(build3)
    assert build3.phase == BuildPhase.CANCELLED
    # 터미널 이후 이벤트는 무시
    apply_event(build3, BuildEvent(BuildPhase.INDEXING, 75, "k", time.time()))
    assert build3.phase == BuildPhase.CANCELLED


def test_elapsed_sec_without_start_is_zero() -> None:
    build = initial_build_state("doc.pdf")
    build.started_at = None
    assert elapsed_sec(build) == 0


def test_session_build_state_single_source_no_legacy_dual_write() -> None:
    """BuildState 단일 원천: 평탄 레거시 키에는 이중 기록하지 않는다 (3B)."""
    sid = "test-build-state-dual"
    SessionManager.reset_all_state(sid)
    build = SessionManager.init_build_state("doc.pdf", "hash1", session_id=sid)
    assert SessionManager.get_build_state(session_id=sid) is not None
    assert SessionManager.get("is_building_rag", False, session_id=sid) is True
    # 3B: 사장된 레거시 플랫 키들은 제거됨.
    assert SessionManager.get("rebuild_error", None, session_id=sid) is None

    SessionManager.update_build_state(
        BuildEvent(BuildPhase.INDEXING, 75, "build_phase_indexing", time.time()),
        session_id=sid,
        status_text="Building vector index...",
        build_token=build.build_token,
    )
    # 3B: 평탄 키는 업데이트하지 않는다. BuildState만 전진한다.
    assert SessionManager.get("rebuild_progress", 0, session_id=sid) == 0
    assert SessionManager.get("rebuild_status", None, session_id=sid) is None
    stored = SessionManager.get_build_state(session_id=sid)
    assert stored is not None
    assert stored.phase == BuildPhase.INDEXING
    assert stored.pct == 75

    complete_build(build, cache_used=False)
    SessionManager.finalize_build_state(build, session_id=sid)
    assert SessionManager.get("rebuild_done", None, session_id=sid) is None
    assert SessionManager.get("is_building_rag", True, session_id=sid) is False
    assert SessionManager.get_build_state(session_id=sid) is not None
    assert SessionManager.get_build_state(session_id=sid).phase == BuildPhase.DONE
    SessionManager.reset_all_state(sid)


def test_finalize_build_state_ignores_stale_terminal_snapshot() -> None:
    """RT-R2-001: a stale finalize must not clobber an already terminal build."""
    sid = "test-build-state-stale-finalize"
    SessionManager.reset_all_state(sid)
    SessionManager.init_build_state("doc.pdf", "hash2", session_id=sid)
    stale = SessionManager.get_build_state(session_id=sid)
    assert stale is not None

    SessionManager.finalize_build_state(
        complete_build(
            SessionManager.get_build_state(session_id=sid), cache_used=False
        ),
        session_id=sid,
    )
    # A late cancellation built from the pre-completion snapshot must be ignored.
    SessionManager.finalize_build_state(cancel_build(stale), session_id=sid)

    stored = SessionManager.get_build_state(session_id=sid)
    assert stored is not None
    assert stored.phase == BuildPhase.DONE
    assert SessionManager.get("rebuild_cancelled", False, session_id=sid) is False
    SessionManager.reset_all_state(sid)


def test_finalize_build_state_ignores_stale_older_build() -> None:
    """A stale worker snapshot of an older replaced build must not clobber a
    newer in-progress build, even when the current build is not terminal."""
    sid = "test-build-state-stale-older-finalize"
    SessionManager.reset_all_state(sid)
    SessionManager.init_build_state("A.pdf", "hashA", session_id=sid)
    snapshot_a = SessionManager.get_build_state(session_id=sid)
    assert snapshot_a is not None

    # A newer upload starts build B while old worker A is still finishing.
    SessionManager.init_build_state("B.pdf", "hashB", session_id=sid)

    # Old worker A finalizes its stale snapshot as done; it must be ignored.
    SessionManager.finalize_build_state(
        complete_build(snapshot_a, cache_used=True), session_id=sid
    )

    stored = SessionManager.get_build_state(session_id=sid)
    assert stored is not None
    assert stored.phase == BuildPhase.PREPARING
    assert stored.file_name == "B.pdf"
    assert SessionManager.get("is_building_rag", False, session_id=sid) is True
    SessionManager.reset_all_state(sid)


def test_finalize_build_state_ignores_stale_same_file_rebuild() -> None:
    """Identity ties (same file/hash, same clock tick) must not let a stale
    snapshot of a replaced build overwrite the newer in-progress build."""
    sid = "test-build-state-stale-same-file-finalize"
    SessionManager.reset_all_state(sid)
    SessionManager.init_build_state("A.pdf", "hashA", session_id=sid)
    snapshot = SessionManager.get_build_state(session_id=sid)
    assert snapshot is not None

    # A newer re-init of the same file starts a fresh build.
    SessionManager.init_build_state("A.pdf", "hashA", session_id=sid)

    # The old worker finalizes its stale snapshot as done; it must be ignored.
    SessionManager.finalize_build_state(
        complete_build(snapshot, cache_used=True), session_id=sid
    )

    stored = SessionManager.get_build_state(session_id=sid)
    assert stored is not None
    assert stored.phase == BuildPhase.PREPARING
    assert SessionManager.get("is_building_rag", False, session_id=sid) is True
    SessionManager.reset_all_state(sid)


def test_finalize_build_state_ignored_after_reset_for_new_file() -> None:
    """A stale finalize must not resurrect a build after a reset cleared it.

    ``reset_for_new_file`` (new upload / clear) sets the stored build state to
    ``None``. A late worker finalizing its old snapshot into that ``None``
    slot must be ignored exactly like the stale-terminal and stale-newer-build
    cases above — otherwise the panel shows the old file as DONE in a session
    that has already moved on.
    """
    sid = "test-build-state-finalize-after-reset"
    SessionManager.reset_all_state(sid)
    SessionManager.init_build_state("A.pdf", "hashA", session_id=sid)
    snapshot_a = SessionManager.get_build_state(session_id=sid)
    assert snapshot_a is not None

    SessionManager.reset_for_new_file(session_id=sid)
    assert SessionManager.get_build_state(session_id=sid) is None

    SessionManager.finalize_build_state(
        complete_build(snapshot_a, cache_used=True), session_id=sid
    )

    assert SessionManager.get_build_state(session_id=sid) is None
    SessionManager.reset_all_state(sid)


def test_update_build_state_ignores_stale_worker_event() -> None:
    """A late progress event from a replaced build must not advance the new one.

    ``update_build_state`` is the progress-path twin of the finalize guard:
    when the caller presents the build_token it owns, an event stamped by an
    older worker is ignored instead of overwriting the current build's
    phase/pct. Without a token the legacy unguarded behavior is preserved.
    """
    sid = "test-build-state-stale-update"
    SessionManager.reset_all_state(sid)
    build_a = SessionManager.init_build_state("A.pdf", "hashA", session_id=sid)
    build_b = SessionManager.init_build_state("B.pdf", "hashB", session_id=sid)
    assert build_a.build_token != build_b.build_token

    SessionManager.update_build_state(
        BuildEvent(BuildPhase.INDEXING, 75, "stale", 0.0),
        session_id=sid,
        build_token=build_a.build_token,
    )
    stored = SessionManager.get_build_state(session_id=sid)
    assert stored is not None
    assert stored.phase == BuildPhase.PREPARING
    assert stored.pct == 0

    SessionManager.update_build_state(
        BuildEvent(BuildPhase.INDEXING, 75, "fresh", 0.0),
        session_id=sid,
        build_token=build_b.build_token,
    )
    stored = SessionManager.get_build_state(session_id=sid)
    assert stored is not None
    assert stored.phase == BuildPhase.INDEXING
    assert stored.pct == 75
    SessionManager.reset_all_state(sid)


def test_update_build_state_ignores_tokenless_non_terminal_event() -> None:
    """A progress event without a build_token must not modify a live build.

    Without a token the caller cannot prove ownership of the current build
    (round-16 identity guard), so a stale worker must not be able to advance
    or regress another worker's progress. Non-terminal token-less events are
    ignored; only finalize_build_state() may store terminal states.
    Regression: before 5bb7cda a token-less INDEXING/90 event regressed a
    CHUNKING/50 build owned by another worker.
    """
    sid = "test-build-state-tokenless-update-ignored"
    SessionManager.reset_all_state(sid)
    build = SessionManager.init_build_state("doc.pdf", "hash1", session_id=sid)
    SessionManager.update_build_state(
        BuildEvent(BuildPhase.CHUNKING, 50, "k", time.time()),
        session_id=sid,
        build_token=build.build_token,
    )
    stored = SessionManager.get_build_state(session_id=sid)
    assert stored is not None
    assert stored.phase == BuildPhase.CHUNKING
    assert stored.pct == 50
    token = stored.build_token

    # Stale worker with no token sends a newer-looking INDEXING/90 event.
    SessionManager.update_build_state(
        BuildEvent(BuildPhase.INDEXING, 90, "stale", time.time()),
        session_id=sid,
        # build_token deliberately omitted
    )
    untouched = SessionManager.get_build_state(session_id=sid)
    assert untouched is not None
    assert untouched.phase == BuildPhase.CHUNKING
    assert untouched.pct == 50
    assert untouched.build_token == token
    SessionManager.reset_all_state(sid)


def test_build_state_accessors_return_copies_not_live_ssot() -> None:
    """Mutating an init/update/finalize return must not tear the stored state."""
    sid = "test-build-state-alias"
    SessionManager.reset_all_state(sid)
    try:
        handed_out = SessionManager.init_build_state("doc.pdf", "hash1", session_id=sid)
        handed_out.pct = 99
        handed_out.error = "external mutation"

        stored = SessionManager.get_build_state(session_id=sid)
        assert stored is not None
        assert stored.pct != 99
        assert stored.error is None

        updated = SessionManager.update_build_state(
            BuildEvent(BuildPhase.INDEXING, 42, "k", time.time()),
            session_id=sid,
            build_token=handed_out.build_token,
        )
        assert updated is not None
        updated.pct = 7
        stored = SessionManager.get_build_state(session_id=sid)
        assert stored is not None
        assert stored.pct == 42
    finally:
        SessionManager.reset_all_state(sid)
