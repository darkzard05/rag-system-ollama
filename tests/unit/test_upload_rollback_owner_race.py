"""Same-session uploads must not let a late rollback delete a newer upload.

A failed upload used to roll back the session reservation unconditionally by
user id. When the same user started a second upload while the first build was
still running, the second upload could succeed and then be deleted by the
first upload's failure cleanup. Cleanup now releases the exact reservation
returned by its own bind, so a concurrent same-user rebind survives.
"""

from __future__ import annotations

import asyncio
import contextlib
import io
from types import SimpleNamespace

import pytest
from fastapi import HTTPException, UploadFile

import api._deps as deps
import api.routes_docs as routes_docs
import common.pdf_utils as pdf_utils
from common.exceptions import VectorStoreError
from core.document_processor import compute_file_hash
from core.session import SessionManager

SID = "shared-upload-session"
USER = "same-user"


class _FakeResourceManager:
    async def get_embedder_for_session(self, session_id: str, model: str | None):
        return object()

    @contextlib.asynccontextmanager
    async def use_embedder(self, embedder=None, **kwargs):
        yield embedder


@pytest.mark.asyncio
async def test_failed_upload_does_not_delete_a_newer_same_session_upload(
    tmp_path, monkeypatch
):
    SessionManager.reset()
    with deps._owners_lock:
        deps._session_owners.clear()
        deps._file_owners.clear()
        deps._pending_file_binds.clear()

    a_started = asyncio.Event()
    b_seen = asyncio.Event()
    release_first = asyncio.Event()

    class _RAG:
        def __init__(self, session_id: str):
            self.session_id = session_id

        async def build_pipeline(self, *, file_name: str, **kwargs):
            if file_name == "a.pdf":
                a_started.set()
                await release_first.wait()
                raise VectorStoreError("first upload fails after second starts")
            return "second upload indexed", False

    srv = SimpleNamespace(
        MAX_PDF_SIZE_BYTES=1024 * 1024,
        PDF_STORAGE_DIR=tmp_path,
        SessionManager=SessionManager,
        RAGSystem=_RAG,
    )

    def _page_count(content: bytes) -> int:
        if content == b"%PDF-second":
            b_seen.set()
        return 1

    monkeypatch.setattr(routes_docs, "_app_server_module", lambda: srv)
    monkeypatch.setattr(routes_docs, "get_resource_manager", _FakeResourceManager)
    monkeypatch.setattr(pdf_utils, "get_pdf_page_count_from_bytes", _page_count)

    async def upload(name: str, payload: bytes):
        return await routes_docs.upload_document(
            file=UploadFile(filename=name, file=io.BytesIO(payload)),
            session_id=SID,
            embedding_model=None,
            user_id=USER,
        )

    task_a = asyncio.create_task(upload("a.pdf", b"%PDF-first"))
    await asyncio.wait_for(a_started.wait(), timeout=2)

    task_b = asyncio.create_task(upload("b.pdf", b"%PDF-second"))
    await asyncio.wait_for(b_seen.wait(), timeout=2)
    # Give the second request a chance to wait on the same-session upload lock.
    for _ in range(20):
        await asyncio.sleep(0)
    release_first.set()

    with pytest.raises(HTTPException) as first_error:
        await asyncio.wait_for(task_a, timeout=2)
    assert first_error.value.status_code == 500

    result_b = await asyncio.wait_for(task_b, timeout=2)
    assert result_b["message"] == "second upload indexed"

    owner_after = deps._session_owner_entry(SID)
    assert owner_after is not None
    assert owner_after[0] == USER
    assert SessionManager.session_exists(SID) is True
    assert (
        SessionManager.get("last_uploaded_file_name", session_id=SID, default=None)
        == "b.pdf"
    )
    b_hash = compute_file_hash("", data=b"%PDF-second")
    with deps._owners_lock:
        b_owner = deps._file_owners.get(b_hash)
    assert b_owner is not None
    assert USER in b_owner[2]

    SessionManager.reset()
    with deps._owners_lock:
        deps._session_owners.clear()
        deps._file_owners.clear()
        deps._pending_file_binds.clear()
