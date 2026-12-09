"""Auth state persistence failure must be reported, not swallowed as success.

Revoke paths already return the ``_save_state()`` result because reporting
success would resurrect credentials on restart. Registration, login, API
key issuance, and admin bootstrap must follow the same rule and roll back
the in-memory entry that could not be persisted.
"""

from __future__ import annotations

import pytest

from security.auth_system import AuthenticationManager


@pytest.fixture()
def mgr(tmp_path) -> AuthenticationManager:
    return AuthenticationManager(
        state_file=str(tmp_path / "auth_state.json"),
        secret_file=str(tmp_path / ".jwt_secret"),
    )


def _break_save(mgr: AuthenticationManager) -> None:
    mgr._save_state = lambda: False  # type: ignore[method-assign]


def test_register_user_reports_save_failure_and_rolls_back(mgr):
    _break_save(mgr)

    assert mgr.register_user("u1", "alice", "pw12345") is False
    assert "u1" not in mgr._users


def test_upsert_admin_reports_save_failure_and_restores_previous(mgr):
    assert mgr.upsert_admin_credentials("admin1", "root", "initial-pw") is True
    previous = mgr._users["admin1"]
    _break_save(mgr)

    assert mgr.upsert_admin_credentials("admin1", "root", "new-pw") is False
    assert mgr._users["admin1"] is previous


def test_create_api_key_reports_save_failure_with_empty_key(mgr):
    assert mgr.register_user("u1", "alice", "pw12345") is True
    _break_save(mgr)

    assert mgr.create_api_key("u1", expires_in=3600) == ""
    assert mgr._api_keys == {}


def test_register_fixed_api_key_reports_save_failure(mgr):
    assert mgr.register_user("u1", "alice", "pw12345") is True
    _break_save(mgr)

    assert mgr.register_fixed_api_key("u1", "sk_fixed", expires_in=3600) is False
    assert mgr.verify_api_key("sk_fixed") is None


def test_authenticate_reports_save_failure_without_issuing_token(mgr):
    assert mgr.register_user("u1", "alice", "pw12345") is True
    _break_save(mgr)

    assert mgr.authenticate("u1", "pw12345") is None
    assert mgr._tokens == {}
    assert mgr._sessions == {}
