"""A corrupt auth state file must fail closed, never silently reset.

Behavior under test: constructing AuthenticationManager over a
corrupt state file raises instead of starting with an empty
deny-list (which would resurrect revoked tokens after bootstrap).
A missing state file is a legitimate fresh start.
"""

import pytest

from src.security.auth_system import AuthenticationManager


def test_corrupt_state_file_raises(tmp_path) -> None:
    state = tmp_path / "auth_state.json"
    state.write_text("{corrupt", encoding="utf-8")

    with pytest.raises(RuntimeError, match="auth state"):
        AuthenticationManager(
            state_file=str(state),
            secret_file=str(tmp_path / ".jwt_secret"),
        )


def test_empty_state_file_raises(tmp_path) -> None:
    state = tmp_path / "auth_state.json"
    state.write_text("", encoding="utf-8")

    with pytest.raises(RuntimeError, match="auth state"):
        AuthenticationManager(
            state_file=str(state),
            secret_file=str(tmp_path / ".jwt_secret"),
        )


def test_missing_state_file_is_fresh_start(tmp_path) -> None:
    mgr = AuthenticationManager(
        state_file=str(tmp_path / "auth_state.json"),
        secret_file=str(tmp_path / ".jwt_secret"),
    )

    assert mgr.register_user("u1", "user1", "pw1") is True
    token, _ = mgr.authenticate("u1", "pw1")
    assert mgr.verify_token(token) == "u1"
    assert mgr.revoke_token(token) is True
    assert mgr.verify_token(token) is None
