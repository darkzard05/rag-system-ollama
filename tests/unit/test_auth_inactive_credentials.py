"""Disabled or deleted users' credentials must not verify.

Behavior under test: after a user is deactivated (is_active=False)
or deleted, both their JWT and their API keys fail verification;
password login already behaves this way.
"""

from src.security.auth_system import AuthenticationManager


def _setup(tmp_path):
    mgr = AuthenticationManager(
        state_file=str(tmp_path / "s.json"),
        secret_file=str(tmp_path / ".sec"),
    )
    assert mgr.register_user("bob", "bob", "pw-bob")
    token, _ = mgr.authenticate("bob", "pw-bob")
    api_key = mgr.create_api_key("bob")
    assert mgr.verify_token(token) == "bob"
    assert mgr.verify_api_key(api_key) == "bob"
    return mgr, token, api_key


def test_inactive_user_jwt_and_api_key_rejected(tmp_path) -> None:
    mgr, token, api_key = _setup(tmp_path)
    mgr._users["bob"]["is_active"] = False
    mgr._save_state()

    assert mgr.verify_token(token) is None
    assert mgr.verify_api_key(api_key) is None
    assert mgr.authenticate("bob", "pw-bob") is None


def test_deleted_user_api_key_rejected(tmp_path) -> None:
    mgr, _token, api_key = _setup(tmp_path)
    del mgr._users["bob"]
    mgr._save_state()

    assert mgr.verify_api_key(api_key) is None


def test_active_user_still_verifies(tmp_path) -> None:
    mgr, token, api_key = _setup(tmp_path)

    assert mgr.verify_token(token) == "bob"
    assert mgr.verify_api_key(api_key) == "bob"
