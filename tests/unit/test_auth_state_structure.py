"""Auth state must be structurally validated at load (fail closed).

Behavior under test: a syntactically valid JSON state file with the
wrong shape (deny_list as string/missing, users as string, malformed
user entries, malformed api key entries, non-object top level) makes
AuthenticationManager construction raise RuntimeError instead of
starting with silently dropped revocations or crashing later with
unhandled AttributeError/KeyError.
"""

import json

import pytest

from src.security.auth_system import AuthenticationManager


def _manager(tmp_path, state: dict | list) -> AuthenticationManager:
    state_file = tmp_path / "auth_state.json"
    state_file.write_text(json.dumps(state), encoding="utf-8")
    return AuthenticationManager(
        state_file=str(state_file),
        secret_file=str(tmp_path / ".jwt_secret"),
    )


def _valid_state() -> dict:
    return {
        "users": {
            "alice": {
                "username": "alice",
                "password_hash": "h",
                "salt": "s",
                "role": "user",
                "is_active": True,
            }
        },
        "sessions": {},
        "api_keys": {},
        "deny_list": ["revoked-token"],
    }


@pytest.mark.parametrize(
    "mutate",
    [
        lambda s: s.update(deny_list="abc"),
        lambda s: s.pop("deny_list"),
        lambda s: s.update(users="alice"),
        lambda s: s.update(users=["alice"]),
        lambda s: s["users"].update(alice="broken"),
        lambda s: s["users"]["alice"].pop("password_hash"),
        lambda s: s["users"]["alice"].pop("salt"),
        lambda s: s.update(api_keys={"k": {"user_id": "alice"}}),
        lambda s: s.pop("users"),
    ],
)
def test_malformed_structure_raises(tmp_path, mutate) -> None:
    state = _valid_state()
    mutate(state)

    with pytest.raises(RuntimeError, match="auth state"):
        _manager(tmp_path, state)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda s: s["users"]["alice"].update(is_active="false"),
        lambda s: s["users"]["alice"].update(is_active=0),
        lambda s: s.update(
            sessions={
                "s1": {
                    "user_id": "alice",
                    "token_id": "t",
                    "token_string": "tok",
                    "expires_at": "2099-01-01",
                }
            }
        ),
        lambda s: s.update(
            api_keys={
                "k": {
                    "token_type": "api_key",
                    "user_id": "alice",
                    "token_string": "k",
                    "expires_at": "2099-01-01",
                }
            }
        ),
    ],
)
def test_wrong_field_types_raise(tmp_path, mutate) -> None:
    state = _valid_state()
    mutate(state)

    with pytest.raises(RuntimeError, match="auth state"):
        _manager(tmp_path, state)


@pytest.mark.parametrize("top_level", [[], None, "text", 42])
def test_non_object_top_level_raises(tmp_path, top_level) -> None:
    with pytest.raises(RuntimeError, match="auth state"):
        _manager(tmp_path, top_level)


def test_valid_structure_loads_and_denies_revoked(tmp_path) -> None:
    mgr = _manager(tmp_path, _valid_state())

    assert mgr.verify_token("revoked-token") is None
