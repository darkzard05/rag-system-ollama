import threading

import pytest

from core.session import SessionManager


@pytest.fixture(autouse=True)
def reset():
    SessionManager.reset()
    yield
    SessionManager.reset()


def test_per_session_isolation():
    """Two sessions should not deadlock each other."""
    completed = {"user_1": False, "user_2": False}

    def user_task(session_id: str):
        SessionManager.set_session_id(session_id)
        SessionManager.init_session()
        SessionManager.set("done", True)
        completed[session_id] = True

    t1 = threading.Thread(target=user_task, args=("user_1",))
    t2 = threading.Thread(target=user_task, args=("user_2",))

    t1.start()
    t2.start()

    t1.join(timeout=5)
    t2.join(timeout=5)

    assert not t1.is_alive(), "t1 deadlocked"
    assert not t2.is_alive(), "t2 deadlocked"
    assert completed["user_1"]
    assert completed["user_2"]


def test_read_only_probes_do_not_create_session_locks():
    """Existence/get probes for unknown ids must not leak lock entries."""
    assert SessionManager.session_exists("ghost-1") is False
    assert SessionManager.get("x", session_id="ghost-2", create=False) is None
    assert SessionManager.delete_session("ghost-3") is False
    assert SessionManager._session_locks == {}


def test_delete_session_removes_its_lock_entry():
    """Create+delete cycles must leave the lock registry at its start size."""
    for i in range(50):
        sid = f"churn-{i}"
        SessionManager.init_session(sid)
        assert SessionManager.delete_session(sid) is True
    assert SessionManager._session_locks == {}
