"""
Unit-test scoped conftest: per-test isolation for the global SessionManager.

The root ``tests/conftest.py`` sets up sys.path and auth isolation, but because
``tests`` is a package, its autouse fixtures are not reliably inherited by
``tests/unit`` tests. This conftest lives at the ``tests/unit`` level so the
reset runs for every unit test.

SessionManager uses a process-global dict as its primary store and a pluggable
UI-sync adapter (set via ``set_ui_sync`` when main.py is imported). Leftover
state — e.g. the grade-decision memo, or an attached StreamlitSessionSync
adapter — leaks across tests and causes order-dependent failures. We reset both
the fallback store and the adapter before/after each test.

NOTE: ``src.core.session.manager`` and ``core.session.manager`` can resolve to
two distinct module objects at runtime, so we reset both aliases.
"""

import pytest

from core.session import SessionManager

try:
    import src.core.session.manager as _src_mgr  # type: ignore
except Exception:  # pragma: no cover
    _src_mgr = None


@pytest.fixture(autouse=True)
def _reset_session_manager_per_test():
    """격리: 테스트 간 전역 세션 상태(_GRADE_MEMO_KEY, _ui_sync) 누수 차단."""
    SessionManager.reset()
    SessionManager.set_ui_sync(None)
    if _src_mgr is not None:
        _src_mgr.SessionManager.reset()
        _src_mgr.SessionManager.set_ui_sync(None)
    yield
    SessionManager.reset()
    SessionManager.set_ui_sync(None)
    if _src_mgr is not None:
        _src_mgr.SessionManager.reset()
        _src_mgr.SessionManager.set_ui_sync(None)


def _clear_prewarm_registries() -> None:
    """Clear every module-global prewarm registry (turn tombstones included)."""
    try:
        from ui.components import reference_plan as _rp
    except Exception:  # pragma: no cover - import-light tests stay light
        return
    with _rp._registry_lock:
        _rp._ACTIVE_PLANS.clear()
        _rp._PREWARM_FUTURES.clear()
        _rp._PREWARM_FILE_HASH.clear()
        _rp._PREWARM_PLAN_HASH.clear()
        _rp._PREWARM_TURN_HASH.clear()
        _rp._PREWARM_TURN_PDF_PATH.clear()
        _rp._PREWARM_TURN_GEN.clear()
        _rp._PREWARM_TURN_FUTURE.clear()
        _rp._PREWARM_TURN_SEQ.clear()
        _rp._PREWARM_SESSION_SEQ.clear()
        _rp._PREWARM_CALLBACK_ATTACHED.clear()


@pytest.fixture(autouse=True)
def _clear_prewarm_registries_per_test():
    """격리: 테스트 간 prewarm 레지스트리(턴 툼스톤 포함) 누수 차단.

    Helpers in individual test files cleared only some registries; a
    tombstone left by one test (same sid/msg_id constants reused) leaked
    into the next. Clearing all registries here makes isolation uniform.
    """
    _clear_prewarm_registries()
    yield
    _clear_prewarm_registries()


def _clear_ownership_registries() -> None:
    """Clear the API ownership registries between tests.

    ``api._session_owners`` / ``api._file_owners`` are the same dict objects
    as ``api._deps``' (imported by reference), so clearing via ``_deps``
    covers both namespaces. Test files used to clear only some registries in
    ad-hoc teardown fixtures; leftover bindings made unrelated auth tests
    order-dependent (same class as the prewarm tombstone leak above).
    """
    try:
        from api import _deps as _deps_mod
    except Exception:  # pragma: no cover - import-light tests stay light
        return
    _deps_mod._session_owners.clear()
    _deps_mod._file_owners.clear()
    _deps_mod._pending_file_binds.clear()


@pytest.fixture(autouse=True)
def _clear_ownership_registries_per_test():
    """격리: 테스트 간 API 소유권 레지스트리(_session_owners/_file_owners/
    _pending_file_binds) 누수 차단."""
    _clear_ownership_registries()
    yield
    _clear_ownership_registries()


@pytest.fixture(autouse=True)
def _clear_memo_instances_per_test():
    """격리: 테스트 간 메모이 래퍼(_memo_instances) 상태 누수 차단.

    모델 풀 공유로 프로세스 내 동일 래퍼가 테스트 간 잔존하므로, 각 테스트
    종료 후 등록된 모든 래퍼의 캐시·단일-flight·통계를 초기화한다.
    """
    yield
    from core.embedding_memo import clear_memo_instances  # lazy, 순환 방지

    clear_memo_instances()
