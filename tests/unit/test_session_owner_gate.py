"""Pin the split between authorizing a session and claiming its ownership.

Four fixes had to correct handlers that claimed a session before validating the
request (``3bbe9f0``/``4d10aa2`` upload, ``e2ce863`` query, ``b538621`` orphan
claim, ``012f644`` missing-session delete). The old ``_require_session_owner``
combined the check with the claim, so calling it in the wrong order reserved
the id. Authorization is now read-only and claiming is explicit.
"""

from __future__ import annotations

import pytest
import src.api.api_server as api
from fastapi import HTTPException

from api import _deps as deps
from core.session import SessionManager


@pytest.fixture(autouse=True)
def _reset_registry():
    deps._session_owners.clear()
    SessionManager.reset()
    yield
    deps._session_owners.clear()
    SessionManager.reset()


def test_check_and_claim_helper_is_gone() -> None:
    assert not hasattr(deps, "_require_session_owner"), (
        "Reintroducing a combined authorize+claim helper re-opens the "
        "claim-before-validation class; use _authorize_session then "
        "_bind_session_owner at the point where the request is known valid."
    )
    assert not hasattr(api, "_require_session_owner")


def test_authorize_does_not_claim_an_unknown_session() -> None:
    deps._authorize_session("never-created", "user-a")
    assert "never-created" not in deps._session_owners


def test_authorize_rejects_an_orphaned_live_session_without_claiming_it() -> None:
    SessionManager.init_session(session_id="orphan")
    with pytest.raises(HTTPException) as exc_info:
        deps._authorize_session("orphan", "user-a")
    assert exc_info.value.status_code == 403
    assert "orphan" not in deps._session_owners


def test_claim_is_first_wins_and_authorization_is_read_only() -> None:
    deps._authorize_session("fresh", "user-a")
    deps._bind_session_owner("fresh", "user-a")
    deps._authorize_session("fresh", "user-a")
    assert deps._session_owners["fresh"][0] == "user-a"

    with pytest.raises(HTTPException) as exc_info:
        deps._authorize_session("fresh", "user-b")
    assert exc_info.value.status_code == 403
    assert deps._session_owners["fresh"][0] == "user-a"
