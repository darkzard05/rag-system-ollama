"""Corrupt PDF uploads are client errors (4xx), never 500.

Behavior under test through the upload handler: a %PDF-magic file with
a broken structure is rejected at validation with 400 before the
session is claimed or anything is persisted, and a PDF that passes
validation but fails build-stage parsing (PDFProcessingError) also
maps to 400 instead of an unhandled 500.
"""

import contextlib
import io
from pathlib import Path

import pytest
from fastapi import HTTPException, UploadFile

import api._deps as deps
import api.routes_docs as routes_docs
from api.routes_docs import upload_document
from common.exceptions import PDFProcessingError
from core.session import SessionManager

SID = "corrupt_upload_sid"
SEED_PDF = Path(__file__).resolve().parents[2] / "tests" / "data" / "2201.07520v1.pdf"


@pytest.fixture(autouse=True)
def _cleanup_upload_state():
    yield
    with deps._owners_lock:
        deps._session_owners.pop(SID, None)
    SessionManager.reset()


def _upload(data: bytes, filename: str = "bad.pdf") -> UploadFile:
    return UploadFile(filename=filename, file=io.BytesIO(data))


@pytest.mark.asyncio
async def test_corrupt_pdf_rejected_400_before_claim() -> None:
    corrupt = b"%PDF-1.4\n" + b"this is not a real pdf structure" * 50

    with pytest.raises(HTTPException) as exc:
        await upload_document(
            file=_upload(corrupt), session_id=SID, embedding_model=None, user_id="u1"
        )

    assert exc.value.status_code == 400
    with deps._owners_lock:
        assert SID not in deps._session_owners


@pytest.mark.asyncio
async def test_build_stage_pdf_failure_maps_to_400(monkeypatch, tmp_path) -> None:
    @contextlib.asynccontextmanager
    async def _fake_use_embedder(embedder=None, **kwargs):
        yield embedder

    class _FakeResourceManager:
        async def get_embedder_for_session(self, session_id, model):
            return object()

        def use_embedder(self, embedder=None, **kwargs):
            return _fake_use_embedder(embedder)

    class _FakeRagSystem:
        def __init__(self, session_id: str) -> None:
            self.session_id = session_id

        async def build_pipeline(self, **kwargs):
            raise PDFProcessingError("broken xref table")

    # The handler resolves the server module preferring
    # ``src.api.api_server`` when both entry-path instances are loaded
    # (full-suite runs), so patch every loaded alias instance.
    import sys

    patched = False
    for name in ("api.api_server", "src.api.api_server"):
        mod = sys.modules.get(name)
        if mod is not None:
            monkeypatch.setattr(mod, "PDF_STORAGE_DIR", str(tmp_path))
            monkeypatch.setattr(mod, "RAGSystem", _FakeRagSystem)
            patched = True
    assert patched
    monkeypatch.setattr(
        routes_docs, "get_resource_manager", lambda: _FakeResourceManager()
    )

    with pytest.raises(HTTPException) as exc:
        await upload_document(
            file=_upload(SEED_PDF.read_bytes(), filename="ok.pdf"),
            session_id=SID,
            embedding_model=None,
            user_id="u1",
        )

    assert exc.value.status_code == 400
