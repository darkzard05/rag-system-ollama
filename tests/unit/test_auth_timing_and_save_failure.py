"""Login timing parity and honest revocation results.

Behavior under test: authenticating an unknown user performs the
same password-verification work as a known user with a wrong
password; when persisting state fails, revoke_token reports failure
instead of success (the in-memory deny still applies locally).
"""

from unittest.mock import patch

from src.security import auth_system
from src.security.auth_system import AuthenticationManager


def _manager(tmp_path) -> AuthenticationManager:
    mgr = AuthenticationManager(
        state_file=str(tmp_path / "s.json"),
        secret_file=str(tmp_path / ".sec"),
    )
    assert mgr.register_user("carol", "carol", "pw-carol")
    return mgr


def test_unknown_user_performs_password_verify_work(tmp_path, monkeypatch) -> None:
    mgr = _manager(tmp_path)
    calls = {"n": 0}
    real_verify = auth_system.PasswordHasher.verify_password

    def counting_verify(password, stored_hash, salt):
        calls["n"] += 1
        return real_verify(password, stored_hash, salt)

    monkeypatch.setattr(
        auth_system.PasswordHasher, "verify_password", staticmethod(counting_verify)
    )

    calls["n"] = 0
    assert mgr.authenticate("carol", "wrong-pw") is None
    known_calls = calls["n"]

    calls["n"] = 0
    assert mgr.authenticate("no-such-user", "wrong-pw") is None
    unknown_calls = calls["n"]

    calls["n"] = 0
    assert mgr.authenticate_by_username("no-such-user", "wrong-pw") is None
    unknown_by_name_calls = calls["n"]

    assert known_calls == 1
    assert unknown_calls == 1
    assert unknown_by_name_calls == 1


def test_revoke_reports_failure_when_save_fails(tmp_path, monkeypatch) -> None:
    mgr = _manager(tmp_path)
    token, _ = mgr.authenticate("carol", "pw-carol")

    def failing_write(path, text):
        raise OSError("disk full")

    monkeypatch.setattr(auth_system, "_secure_atomic_write_text", failing_write)

    assert mgr.revoke_token(token) is False
    # Locally the token is still denied (fail-closed in process).
    assert mgr.verify_token(token) is None


def test_locked_user_performs_password_verify_work(tmp_path, monkeypatch) -> None:
    mgr = _manager(tmp_path)
    for _ in range(5):
        assert mgr.authenticate("carol", "wrong-pw") is None
    calls = {"n": 0}
    real_verify = auth_system.PasswordHasher.verify_password

    def counting_verify(password, stored_hash, salt):
        calls["n"] += 1
        return real_verify(password, stored_hash, salt)

    monkeypatch.setattr(
        auth_system.PasswordHasher, "verify_password", staticmethod(counting_verify)
    )
    assert mgr.authenticate("carol", "pw-carol") is None
    assert calls["n"] == 1


def test_logout_reports_failure_when_save_fails(tmp_path, monkeypatch) -> None:
    mgr = _manager(tmp_path)
    _token, session_id = mgr.authenticate("carol", "pw-carol")

    def failing_write(path, text):
        raise OSError("disk full")

    monkeypatch.setattr(auth_system, "_secure_atomic_write_text", failing_write)

    assert mgr.logout(session_id) is False


def test_revoke_succeeds_when_save_works(tmp_path) -> None:
    mgr = _manager(tmp_path)
    token, _ = mgr.authenticate("carol", "pw-carol")

    with patch.object(
        auth_system,
        "_secure_atomic_write_text",
        wraps=auth_system._secure_atomic_write_text,
    ):
        assert mgr.revoke_token(token) is True
    assert mgr.verify_token(token) is None
