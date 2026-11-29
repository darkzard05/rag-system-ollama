"""Regressions for API ownership and lock-table boundaries."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi import HTTPException

import api.routes_chat as routes_chat
from api._deps import _session_owners
from api.routes_docs import _persist_lock_for, _persist_locks


@pytest.fixture
def _clean_owners() -> None:
    _session_owners.clear()
    yield
    _session_owners.clear()


@pytest.mark.asyncio
@pytest.mark.usefixtures("_clean_owners")
async def test_bound_session_delete_has_no_existence_oracle() -> None:
    """A non-owner gets the same 403 for an existing and a missing session."""
    from api._deps import _bind_session_owner

    _bind_session_owner("victim-session", "user-a")
    _bind_session_owner("missing-session", "user-a")
    srv = SimpleNamespace(
        SessionManager=SimpleNamespace(
            session_exists=lambda sid: sid == "victim-session",
            delete_session=lambda _sid: True,
        )
    )
    statuses: list[int] = []
    with patch.object(routes_chat, "_app_server_module", return_value=srv):
        for sid in ("victim-session", "missing-session"):
            with pytest.raises(HTTPException) as exc_info:
                await routes_chat.delete_session(sid, user_id="user-b")
            statuses.append(exc_info.value.status_code)

    assert statuses == [403, 403]


@pytest.mark.asyncio
@pytest.mark.usefixtures("_clean_owners")
async def test_unbound_existing_session_cannot_be_claimed() -> None:
    """An orphaned live session is not a free session for any authenticated user."""
    from api.schemas import QueryRequest
    from core.session import SessionManager

    sid = "orphan-session"
    SessionManager.init_session(sid)
    deleted: list[str] = []

    def _delete(sid: str) -> bool:
        deleted.append(sid)
        return True

    srv = SimpleNamespace(
        SessionManager=SimpleNamespace(
            session_exists=lambda _sid: True,
            get=lambda key, default=None, session_id=None: (
                "doc.pdf" if key == "last_uploaded_file_name" else default
            ),
            set_session_id=lambda _sid: None,
            init_session=lambda **_kwargs: None,
            delete_session=_delete,
        ),
        RAGSystem=lambda **_kwargs: pytest.fail("query must not run for an orphan"),
    )
    try:
        with patch.object(routes_chat, "_app_server_module", return_value=srv):
            with pytest.raises(HTTPException) as exc_info:
                await routes_chat.delete_session(sid, user_id="attacker")
            assert exc_info.value.status_code == 403
            with pytest.raises(HTTPException) as exc_info:
                await routes_chat.query_rag(
                    QueryRequest(query="secret", session_id=sid),
                    user_id="attacker",
                    _session_ctx="default",
                )
            assert exc_info.value.status_code == 403
        assert deleted == []
        assert sid not in _session_owners
        assert SessionManager.session_exists(sid)
    finally:
        SessionManager.delete_session(sid)


def test_persist_lock_table_is_bounded() -> None:
    """Unique upload paths must not grow the lock table without limit."""
    _persist_locks.clear()
    for index in range(1024):
        _persist_lock_for(f"C:/library/doc-{index}.pdf")
    assert len(_persist_locks) <= 256
