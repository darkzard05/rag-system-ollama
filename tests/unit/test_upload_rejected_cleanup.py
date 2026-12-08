"""A build-stage rejected upload must leave nothing behind.

Behavior under test through the real upload route and pipeline: a
blank PDF passes pre-validation but fails the build with
EmptyPDFError (400). Afterwards the persisted library file and its
ownership entry are gone, the session claim the rejected upload made
is released, the just-created session state is removed, and another
user can upload to the same session id.
"""

import contextlib
import io
import sys
from unittest.mock import AsyncMock, MagicMock

import pytest
from httpx import ASGITransport, AsyncClient

import api._deps as deps
import api.routes_docs as routes_docs
from api._deps import verify_token
from common.exceptions import VectorStoreError
from core.document_processor import compute_file_hash
from core.session import SessionManager

SID = "rejected-upload-sid"


@contextlib.asynccontextmanager
async def _fake_use_embedder(embedder=None, **kwargs):
    yield embedder


class _FakeResourceManager:
    async def get_embedder_for_session(self, session_id, model):
        return object()

    def use_embedder(self, embedder=None, **kwargs):
        return _fake_use_embedder(embedder)


@pytest.fixture(autouse=True)
def _upload_env(tmp_path, monkeypatch):
    import pymupdf

    import api.api_server as srv

    for name in ("api.api_server", "src.api.api_server"):
        mod = sys.modules.get(name)
        if mod is not None:
            monkeypatch.setattr(mod, "PDF_STORAGE_DIR", str(tmp_path))
    monkeypatch.setattr(
        routes_docs, "get_resource_manager", lambda: _FakeResourceManager()
    )
    holder = {"user_id": "alice"}

    async def _override():
        return holder["user_id"]

    srv.app.dependency_overrides[verify_token] = _override
    SessionManager.reset()
    with deps._owners_lock:
        deps._session_owners.pop(SID, None)
    yield holder, tmp_path, srv
    srv.app.dependency_overrides.pop(verify_token, None)
    with deps._owners_lock:
        deps._session_owners.pop(SID, None)
    SessionManager.reset()


def _blank_pdf() -> bytes:
    import pymupdf

    doc = pymupdf.open()
    doc.new_page()
    data = doc.tobytes()
    doc.close()
    return data


def _good_pdf() -> bytes:
    import pymupdf

    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "hello world this is text")
    data = doc.tobytes()
    doc.close()
    return data


@pytest.mark.asyncio
async def test_build_rejected_upload_leaves_nothing_behind(_upload_env, monkeypatch):
    holder, tmp_path, srv = _upload_env
    blank = _blank_pdf()
    blank_hash = compute_file_hash("", data=blank)
    transport = ASGITransport(srv.app, raise_app_exceptions=False)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/api/v1/upload",
            files={"file": ("blank.pdf", io.BytesIO(blank), "application/pdf")},
            data={"session_id": SID},
        )
        assert resp.status_code == 400

        assert not (tmp_path / f"{blank_hash}.pdf").exists()
        with deps._owners_lock:
            assert blank_hash not in deps._file_owners
            assert SID not in deps._session_owners
        assert SessionManager.session_exists(SID) is False

        served = await client.get(f"/api/v1/pdf/{blank_hash}")
        assert served.status_code == 403

        # Another user can now claim the same session id with a good PDF.
        holder["user_id"] = "bob"
        fake_rag = MagicMock()
        fake_rag.return_value.build_pipeline = AsyncMock(
            return_value=("인덱싱 완료", False)
        )
        for name in ("api.api_server", "src.api.api_server"):
            mod = sys.modules.get(name)
            if mod is not None:
                monkeypatch.setattr(mod, "RAGSystem", fake_rag)
        resp_bob = await client.post(
            "/api/v1/upload",
            files={"file": ("good.pdf", io.BytesIO(_good_pdf()), "application/pdf")},
            data={"session_id": SID},
        )
        assert resp_bob.status_code == 200, resp_bob.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "exc_type", [VectorStoreError("index down"), RuntimeError("build blew up")]
)
async def test_any_build_failure_cleans_up_and_returns_json(
    _upload_env, monkeypatch, exc_type
):
    _holder, tmp_path, srv = _upload_env
    good = _good_pdf()
    good_hash = compute_file_hash("", data=good)

    fake_rag = MagicMock()
    fake_rag.return_value.build_pipeline = AsyncMock(side_effect=exc_type)
    for name in ("api.api_server", "src.api.api_server"):
        mod = sys.modules.get(name)
        if mod is not None:
            monkeypatch.setattr(mod, "RAGSystem", fake_rag)

    transport = ASGITransport(srv.app, raise_app_exceptions=False)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/api/v1/upload",
            files={"file": ("good.pdf", io.BytesIO(good), "application/pdf")},
            data={"session_id": SID},
        )

        assert resp.status_code == 500
        assert resp.json() == {"detail": "문서 업로드 처리 중 오류가 발생했습니다."}
        assert not (tmp_path / f"{good_hash}.pdf").exists()
        with deps._owners_lock:
            assert good_hash not in deps._file_owners
            assert SID not in deps._session_owners
        assert SessionManager.session_exists(SID) is False


@pytest.mark.asyncio
async def test_init_session_failure_cleans_up_and_returns_json(
    _upload_env, monkeypatch
):
    _holder, tmp_path, srv = _upload_env
    good = _good_pdf()
    good_hash = compute_file_hash("", data=good)

    def _boom_init(session_id=None, **kwargs):
        raise RuntimeError("init boom")

    for name in ("api.api_server", "src.api.api_server"):
        mod = sys.modules.get(name)
        if mod is not None:
            monkeypatch.setattr(
                mod.SessionManager, "init_session", staticmethod(_boom_init)
            )

    transport = ASGITransport(srv.app, raise_app_exceptions=False)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/api/v1/upload",
            files={"file": ("good.pdf", io.BytesIO(good), "application/pdf")},
            data={"session_id": SID},
        )

        assert resp.status_code == 500
        assert resp.json() == {"detail": "문서 업로드 처리 중 오류가 발생했습니다."}
        assert not (tmp_path / f"{good_hash}.pdf").exists()
        with deps._owners_lock:
            assert SID not in deps._session_owners
            assert good_hash not in deps._file_owners


@pytest.mark.asyncio
async def test_rejected_upload_preserves_preexisting_shared_file(_upload_env):
    holder, tmp_path, srv = _upload_env
    blank = _blank_pdf()
    blank_hash = compute_file_hash("", data=blank)
    persisted = tmp_path / f"{blank_hash}.pdf"
    persisted.write_bytes(blank)
    deps._bind_file_owner(blank_hash, "bob")

    transport = ASGITransport(srv.app, raise_app_exceptions=False)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/api/v1/upload",
            files={"file": ("blank.pdf", io.BytesIO(blank), "application/pdf")},
            data={"session_id": SID},
        )
        assert resp.status_code == 400

        assert persisted.exists()
        with deps._owners_lock:
            entry = deps._file_owners.get(blank_hash)
            assert entry is not None
            assert "bob" in entry[2]
            assert "alice" not in entry[2]
            assert SID not in deps._session_owners
