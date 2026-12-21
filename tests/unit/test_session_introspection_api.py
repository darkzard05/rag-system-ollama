"""Read-only session introspection endpoints (api/routes_session.py).

Pins the read-only authorization preamble (validate -> reject-foreign ->
404 -> authorize, never claiming), the wire-safe projections (no pdf_path,
no build_token, no runtime payloads such as documents/metrics), and the
owner/foreign/missing-session status codes. Mirrors the gate-test pattern:
direct handler calls against the real SessionManager and _deps registry.
"""

from __future__ import annotations

import pytest
from fastapi import HTTPException
from langchain_core.documents import Document

from api import _deps as deps
from api import routes_session
from core.session import SessionManager


@pytest.fixture(autouse=True)
def _reset_registry():
    deps._session_owners.clear()
    SessionManager.reset()
    yield
    deps._session_owners.clear()
    SessionManager.reset()


def _seed_bound_session(sid: str, user_id: str = "user-a") -> None:
    SessionManager.init_session(session_id=sid)
    deps._bind_session_owner(sid, user_id)


@pytest.mark.asyncio
async def test_list_session_documents_projects_pool():
    sid = "introspect-docs-sid"
    _seed_bound_session(sid)
    SessionManager.add_doc_to_pool(
        "h-a", "A.pdf", "/tmp/secret/a.pdf", total_pages=7, ready=True, session_id=sid
    )
    SessionManager.add_doc_to_pool(
        "h-b", "B.pdf", "/tmp/secret/b.pdf", ready=False, session_id=sid
    )
    SessionManager.set("file_hash", "h-b", session_id=sid)

    resp = await routes_session.list_session_documents(sid, user_id="user-a")

    assert resp.session_id == sid
    by_hash = {d.file_hash: d for d in resp.documents}
    assert by_hash["h-a"].active is False
    assert by_hash["h-a"].ready is True
    assert by_hash["h-a"].total_pages == 7
    assert by_hash["h-b"].active is True
    assert by_hash["h-b"].ready is False
    # pdf_path (server filesystem path) must never cross the wire.
    assert all("pdf_path" not in d.model_dump() for d in resp.documents)


@pytest.mark.asyncio
async def test_list_session_messages_projects_scalars_only():
    sid = "introspect-messages-sid"
    _seed_bound_session(sid)
    SessionManager.add_message("user", "question", session_id=sid)
    SessionManager.add_message(
        "assistant",
        "answer",
        msg_type="general",
        documents=[Document(page_content="doc", metadata={"page": 1})],
        metrics={"latency": 1.0},
        citations=[{"doc_id": 1, "anchor": "x"}],
        session_id=sid,
    )

    resp = await routes_session.list_session_messages(sid, user_id="user-a")

    assert len(resp.messages) == 2
    assert resp.messages[0].role == "user"
    assert resp.messages[0].content == "question"
    assert resp.messages[1].content == "answer"
    dumped = resp.model_dump()
    assert "documents" not in dumped
    assert "metrics" not in dumped
    assert "citations" not in dumped


@pytest.mark.asyncio
async def test_get_build_progress_projects_state_without_token():
    sid = "introspect-progress-sid"
    _seed_bound_session(sid)
    SessionManager.init_build_state("A.pdf", "h-a", session_id=sid)

    resp = await routes_session.get_session_build_progress(sid, user_id="user-a")

    # init_build_state marks the session as building.
    assert resp.building is True
    assert resp.phase == "preparing"
    assert resp.file_name == "A.pdf"
    # build_token is an internal correlation token and stays private.
    assert "build_token" not in resp.model_dump()


@pytest.mark.asyncio
async def test_build_progress_without_state_is_idle():
    sid = "introspect-progress-idle-sid"
    _seed_bound_session(sid)

    resp = await routes_session.get_session_build_progress(sid, user_id="user-a")

    assert resp.phase == "idle"
    assert resp.pct == 0


@pytest.mark.asyncio
async def test_missing_session_is_404_without_claiming():
    with pytest.raises(HTTPException) as exc:
        await routes_session.list_session_documents("ghost-sid", user_id="user-a")
    assert exc.value.status_code == 404
    # A read must never reserve the id it probed.
    assert "ghost-sid" not in deps._session_owners


@pytest.mark.asyncio
async def test_foreign_owned_session_is_403():
    sid = "introspect-foreign-sid"
    _seed_bound_session(sid, user_id="user-a")

    with pytest.raises(HTTPException) as exc:
        await routes_session.list_session_messages(sid, user_id="user-b")
    assert exc.value.status_code == 403


@pytest.mark.asyncio
async def test_unbound_live_session_is_403():
    sid = "introspect-orphan-sid"
    SessionManager.init_session(session_id=sid)

    with pytest.raises(HTTPException) as exc:
        await routes_session.get_session_build_progress(sid, user_id="user-a")
    assert exc.value.status_code == 403
    assert sid not in deps._session_owners


@pytest.mark.asyncio
async def test_read_endpoints_never_claim_ownership():
    sid = "introspect-noclaim-sid"
    _seed_bound_session(sid)
    SessionManager.add_doc_to_pool(
        "h-a", "A.pdf", "/tmp/a.pdf", ready=True, session_id=sid
    )
    SessionManager.add_message("user", "q", session_id=sid)
    before = dict(deps._session_owners)

    await routes_session.list_session_documents(sid, user_id="user-a")
    await routes_session.list_session_messages(sid, user_id="user-a")
    await routes_session.get_session_build_progress(sid, user_id="user-a")

    assert deps._session_owners == before


@pytest.mark.asyncio
async def test_list_models_returns_catalog(monkeypatch):
    # resolve_available_models_for_ui is synchronous; the handler offloads it
    # with asyncio.to_thread, so the fake must be a plain function too.
    def _fake_resolve():
        return ["llm-a", "llm-b"], True

    monkeypatch.setattr("core._loaders.resolve_available_models_for_ui", _fake_resolve)
    resp = await routes_session.list_models(user_id="user-a")
    assert resp.models == ["llm-a", "llm-b"]
    assert resp.ollama_reachable is True
