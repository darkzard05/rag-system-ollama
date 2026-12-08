"""Logout must answer uniformly and always consume the presented token.

Behavior under test through the logout handler: whatever session_id
is supplied (foreign-owned, missing, or the caller's own), a valid
caller gets the same 200 response and their presented token is
revoked; a foreign session itself is never deleted by the caller's
logout.
"""

import time

import pytest
from fastapi.security import HTTPAuthorizationCredentials

import api._deps as deps
from api.api_server import auth_manager, logout
from api.schemas import LogoutRequest

FOREIGN_SID = "logout-foreign-sid"
MISSING_SID = "logout-missing-sid"


@pytest.fixture(autouse=True)
def _cleanup_logout_state():
    yield
    with deps._owners_lock:
        deps._session_owners.pop(FOREIGN_SID, None)


def _login(user_id: str, username: str) -> tuple[str, str]:
    auth_manager.register_user(user_id, username, "pw-" + user_id)
    result = auth_manager.authenticate(user_id, "pw-" + user_id)
    assert result is not None
    return result


async def _call_logout(token: str, user_id: str, session_id: str | None) -> dict:
    return await logout(
        request=LogoutRequest(session_id=session_id),
        credentials=HTTPAuthorizationCredentials(scheme="bearer", credentials=token),
        user_id=user_id,
    )


@pytest.mark.asyncio
async def test_logout_foreign_session_uniform_200_and_revokes_token() -> None:
    auth_manager.register_user("logout-owner", "logout-owner", "pw-owner")
    with deps._owners_lock:
        deps._session_owners[FOREIGN_SID] = ("logout-owner", time.time() + 99999)
    token, _auth_sid = _login("logout-caller", "logout-caller")

    result = await _call_logout(token, "logout-caller", FOREIGN_SID)

    assert result == {"message": "로그아웃되었습니다."}
    assert auth_manager.verify_token(token) is None
    with deps._owners_lock:
        assert deps._session_owners[FOREIGN_SID][0] == "logout-owner"


@pytest.mark.asyncio
async def test_logout_missing_session_uniform_200_and_revokes_token() -> None:
    token, _auth_sid = _login("logout-caller2", "logout-caller2")

    result = await _call_logout(token, "logout-caller2", MISSING_SID)

    assert result == {"message": "로그아웃되었습니다."}
    assert auth_manager.verify_token(token) is None


@pytest.mark.asyncio
async def test_logout_cannot_kill_orphan_auth_session_after_restart() -> None:
    """Owner registry is memory-only; after a restart an auth session whose
    owner entry is gone still belongs to its user and must survive a
    foreign logout attempt (while the caller's token is consumed)."""
    alice_token, alice_auth_sid = _login("logout-alice", "logout-alice")
    bob_token, _bob_auth_sid = _login("logout-bob", "logout-bob")

    result = await _call_logout(bob_token, "logout-bob", alice_auth_sid)

    assert result == {"message": "로그아웃되었습니다."}
    # Bob's own credential is consumed; Alice's session and token survive.
    assert auth_manager.verify_token(bob_token) is None
    assert auth_manager.verify_token(alice_token) == "logout-alice"
    session = auth_manager.get_session(alice_auth_sid)
    assert session is not None and session.is_active is True


@pytest.mark.asyncio
async def test_logout_own_auth_session_still_logs_out() -> None:
    token, auth_sid = _login("logout-caller3", "logout-caller3")

    result = await _call_logout(token, "logout-caller3", auth_sid)

    assert result == {"message": "로그아웃되었습니다."}
    assert auth_manager.verify_token(token) is None
    session = auth_manager.get_session(auth_sid)
    assert session is None or session.is_active is False
