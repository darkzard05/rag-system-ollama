"""Query handlers must fail closed on ownership before document state.

Behavior under test: a foreign-owned session gets the same 403 from
/api/v1/query and /api/v1/stream_query whether or not it has a
document uploaded, so the status code cannot oracle the foreign
session's document state. Claim semantics are unchanged: a rejected
request still does not reserve the session id.
"""

import time

import pytest
from fastapi import HTTPException

import api._deps as deps
from api.routes_chat import query_rag, stream_query_rag
from api.schemas import QueryRequest
from core.session import SessionManager

OWNER = "oracle-owner"
FOREIGN = "oracle-foreign"
PREFIX = "oracle_sid_"


@pytest.fixture(autouse=True)
def _cleanup_oracle_state():
    yield
    with deps._owners_lock:
        for key in [k for k in deps._session_owners if k.startswith(PREFIX)]:
            deps._session_owners.pop(key, None)
    SessionManager.reset()


def _bind(sid: str, user_id: str) -> None:
    with deps._owners_lock:
        deps._session_owners[sid] = (user_id, time.time() + 99999)


def _seed(sid: str, *, with_doc: bool) -> None:
    SessionManager.init_session(sid)
    if with_doc:
        SessionManager.set("last_uploaded_file_name", "secret.pdf", session_id=sid)
    _bind(sid, OWNER)


def _request(sid: str) -> QueryRequest:
    return QueryRequest(query="hello", session_id=sid)


@pytest.mark.asyncio
async def test_query_foreign_owned_without_doc_is_403_not_400() -> None:
    sid = PREFIX + "q_nodoc"
    _seed(sid, with_doc=False)

    with pytest.raises(HTTPException) as exc:
        await query_rag(_request(sid), user_id=FOREIGN, _session_ctx=sid)

    assert exc.value.status_code == 403


@pytest.mark.asyncio
async def test_query_foreign_owned_with_doc_is_403() -> None:
    sid = PREFIX + "q_doc"
    _seed(sid, with_doc=True)

    with pytest.raises(HTTPException) as exc:
        await query_rag(_request(sid), user_id=FOREIGN, _session_ctx=sid)

    assert exc.value.status_code == 403


@pytest.mark.asyncio
async def test_query_missing_session_still_400_upload_first() -> None:
    sid = PREFIX + "q_missing"

    with pytest.raises(HTTPException) as exc:
        await query_rag(_request(sid), user_id=FOREIGN, _session_ctx=sid)

    assert exc.value.status_code == 400
    # The rejected request must not have claimed the id.
    with deps._owners_lock:
        assert sid not in deps._session_owners


@pytest.mark.asyncio
async def test_stream_query_foreign_owned_without_doc_is_403_not_400() -> None:
    sid = PREFIX + "s_nodoc"
    _seed(sid, with_doc=False)

    with pytest.raises(HTTPException) as exc:
        await stream_query_rag(
            _request(sid), fastapi_request=None, user_id=FOREIGN, _session_ctx=sid
        )

    assert exc.value.status_code == 403


@pytest.mark.asyncio
async def test_query_own_session_without_doc_is_400() -> None:
    sid = PREFIX + "q_own_nodoc"
    _seed(sid, with_doc=False)

    with pytest.raises(HTTPException) as exc:
        await query_rag(_request(sid), user_id=OWNER, _session_ctx=sid)

    assert exc.value.status_code == 400
