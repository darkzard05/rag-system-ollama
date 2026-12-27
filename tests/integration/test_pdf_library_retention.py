"""
PDF 라이브러리 보존 수명주기 테스트 (F3 - TDD).

검증 대상:
1. API 업로드 PDF는 세션 삭제 이후에도 서빙 가능 (pdf_library_path 마커)
2. 업로드 직후 동일 file_hash로 PDF 서빙 가능 (라이브러리 디렉터리 이동 회귀 가드)
3. 보존 기간(_PDF_RETENTION_DAYS)을 초과한 라이브러리 PDF와 소유권 항목 제거
4. 최근 라이브러리 PDF는 스윕에서 보존
5. UI 전용 임시 파일(pdf_file_path만 설정)은 세션 삭제 시 여전히 제거 (스킵 조건 잠금)

테스트 환경: Ollama 불필요. 업로드 시 RAGSystem/get_embedder 를 모킹합니다.
"""

import io
import os
import time
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import src.api.api_server as api
from fastapi.testclient import TestClient
from src.api.api_server import app, verify_token

from core.session import SessionManager

client = TestClient(app)


def _minimal_pdf_bytes() -> bytes:
    """파싱 가능한 1페이지 PDF (구조가 깨진 바이트는 업로드 검증에서 400)."""
    import pymupdf

    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "hello")
    return doc.tobytes()


async def _override_verify_token():
    return "test-user"


@pytest.fixture(autouse=True)
def _auth_override_and_cleanup():
    """동일 사용자('test-user') 인증 우회 + 세션 상태 격리.

    다른 테스트 모듈이 남긴 verify_token 오버라이드가 인증 검증을
    우회하지 않도록 제거하고, 각 테스트 후 세션 상태를 초기화합니다.
    """
    app.dependency_overrides.pop(verify_token, None)
    SessionManager.reset()
    app.dependency_overrides[verify_token] = _override_verify_token
    yield
    app.dependency_overrides.pop(verify_token, None)
    SessionManager.reset()


@pytest.fixture
def pdf_storage(tmp_path: Path) -> Path:
    """PDF_STORAGE_DIR을 임시 디렉터리로 패치합니다.

    업로드 → 세션 삭제 → 서빙이 모두 동일한 스토리지 루트를 사용하도록
    테스트 전체 구간에서 상수를 패치합니다.
    """
    with patch("src.api.api_server.PDF_STORAGE_DIR", str(tmp_path)):
        yield tmp_path


def _upload(session_id: str, pdf_bytes: bytes | None = None):
    """무거운 리소스(RAGSystem, embedder)를 모킹하여 업로드를 수행합니다.

    ``pdf_bytes`` 를 생략하면 새 최소 PDF를 생성한다. 공유 파일 시나리오에서는
    반드시 동일 바이트를 사용해야 한다 — pymupdf PDF는 생성 타임스탬프를
    embed하므로 호출마다 해시가 달라져 "동일 콘텐츠 공유" 전제가 깨진다.
    """
    mock_rag_system = MagicMock()
    mock_rag_system.return_value.build_pipeline = AsyncMock(
        return_value=("인덱싱 완료", False)
    )
    pdf = {
        "file": (
            "test.pdf",
            io.BytesIO(pdf_bytes or _minimal_pdf_bytes()),
            "application/pdf",
        )
    }
    with (
        patch("src.api.api_server.RAGSystem", mock_rag_system),
        patch(
            "src.core.resource_manager.ResourceManager.get_embedder_for_session",
            new_callable=AsyncMock,
        ),
    ):
        return client.post(
            "/api/v1/upload",
            files=pdf,
            data={"session_id": session_id},
        )


def test_uploaded_pdf_survives_session_deletion(pdf_storage: Path):
    """API 업로드 PDF는 세션 삭제 이후에도 서빙 가능해야 합니다 (라이브러리 보존)."""
    resp = _upload("lib-sess")
    assert resp.status_code == 200, resp.text
    data = resp.json()
    file_hash = data["file_hash"]
    session_id = data["session_id"]

    del_resp = client.delete(f"/api/v1/session/{session_id}")
    assert del_resp.status_code == 200, del_resp.text

    pdf_resp = client.get(f"/api/v1/pdf/{file_hash}")
    assert pdf_resp.status_code == 200
    assert pdf_resp.headers["content-type"].startswith("application/pdf")


def test_uploaded_pdf_servable_after_upload(pdf_storage: Path):
    """업로드 직후 동일 file_hash로 PDF 서빙이 가능해야 합니다 (디렉터리 이동 가드)."""
    resp = _upload("serve-sess")
    assert resp.status_code == 200, resp.text
    file_hash = resp.json()["file_hash"]

    pdf_resp = client.get(f"/api/v1/pdf/{file_hash}")
    assert pdf_resp.status_code == 200
    assert pdf_resp.headers["content-type"].startswith("application/pdf")


def test_rejected_upload_preserves_shared_library_file(pdf_storage: Path):
    """빌드 실패 업로드가 보관 중인 라이브러리 파일을 삭제하면 안 된다.

    f3275fc 계약: 업로드 신원(pdf_file_path + pdf_library_path)은 빌드 전에
    게시된다. 빌드가 실패해도 신원이 게시되어 있으므로 세션 정리 시
    pdf_library_path 마커가 살아남고 content-addressed 라이브러리 파일이
    보존된다.

    수정 전 결함 경로: 빌드 후 게시 → 빌드 실패 시 PipelineBuilder의
    speculative commit이 남긴 pdf_file_path만 있고 pdf_library_path 없이
    세션이 정리된다. 다른 세션의 live 참조 보호(_delete_session_locked의
    remaining_paths 검사)는 이전 세션이 이미 TTL/삭제로 사라진 상태에서는
    동작하지 않으므로, 30일 보관 중인 파일이 삭제된다. 이 테스트는 첫
    세션을 먼저 정리해 그 상태를 재현한다.

    실제 RAGSystem/PipelineBuilder를 통과시킨다: _build_impl만 실패로
    교체해야 speculative commit(빌드 시작 전 file_hash/pdf_file_path 커밋)이
    실제로 발생한다. RAGSystem 통째 모킹은 이 경로를 우회해 회귀를 놓친다.
    또한 두 업로드는 반드시 동일 바이트를 써야 한다 — pymupdf PDF는 호출마다
    해시가 달라져 공유 전제가 깨진다.
    """
    from common.exceptions import VectorStoreError
    from core.pipeline_builder import PipelineBuilder

    # 동일 바이트를 한 번만 생성해 두 업로드가 공유한다 (해시 동일성 전제).
    shared_bytes = _minimal_pdf_bytes()

    # 첫 업로드 성공: 공유 라이브러리 파일 생성 + 소유자 바인딩.
    resp1 = _upload("lib-owner-sess", pdf_bytes=shared_bytes)
    assert resp1.status_code == 200, resp1.text
    file_hash = resp1.json()["file_hash"]
    lib_file = pdf_storage / f"{file_hash}.pdf"
    assert lib_file.exists()

    # 첫 세션을 먼저 정리(TTL/만료 semantics): 라이브러리는 마커로 보존되지만
    # live-session 참조 보호는 이 시점부터 사라진다.
    assert SessionManager.delete_session("lib-owner-sess") is True
    assert lib_file.exists()

    # 동일 바이트 재업로드, 실제 빌드 경로에서 인덱싱 실패.
    async def failing_impl(self, *args, **kwargs):
        raise VectorStoreError("index failed")

    pdf = {"file": ("test.pdf", io.BytesIO(shared_bytes), "application/pdf")}
    with (
        patch.object(PipelineBuilder, "_build_impl", failing_impl),
        patch(
            "src.core.resource_manager.ResourceManager.get_embedder_for_session",
            new_callable=AsyncMock,
        ),
    ):
        resp2 = client.post(
            "/api/v1/upload",
            files=pdf,
            data={"session_id": "rejected-sess"},
        )
    assert resp2.status_code == 500, resp2.text

    # 보관 중인 라이브러리 파일은 살아남아야 한다 (세션 정리가 삭제하지 않음).
    assert lib_file.exists()


def test_library_sweep_removes_expired_files(tmp_path: Path):
    """보존 기간(_PDF_RETENTION_DAYS)을 초과한 라이브러리 PDF와 소유권 항목을 제거합니다."""
    stale_hash = "a" * 64
    stale_file = tmp_path / f"{stale_hash}.pdf"
    stale_file.write_bytes(b"%PDF-1.4 expired")
    old_time = time.time() - 31 * 24 * 3600
    os.utime(stale_file, (old_time, old_time))
    api._bind_file_owner(stale_hash, "user-x")

    with patch("src.api.api_server.PDF_STORAGE_DIR", str(tmp_path)):
        api._sweep_expired_library_files()

    assert not stale_file.exists()
    assert stale_hash not in api._file_owners


def test_library_sweep_keeps_recent_files(tmp_path: Path):
    """최근(보존 기간 내) 라이브러리 PDF와 소유권 항목은 스윕에서 보존됩니다."""
    fresh_hash = "b" * 64
    fresh_file = tmp_path / f"{fresh_hash}.pdf"
    fresh_file.write_bytes(b"%PDF-1.4 fresh")
    api._bind_file_owner(fresh_hash, "user-x")

    with patch("src.api.api_server.PDF_STORAGE_DIR", str(tmp_path)):
        api._sweep_expired_library_files()

    assert fresh_file.exists()
    assert fresh_hash in api._file_owners


def test_retained_pdf_owner_outlives_session_ttl(tmp_path: Path):
    """A PDF kept for 30 days must stay serveable after the 7-day session TTL."""
    file_hash = "c" * 64
    pdf_file = tmp_path / f"{file_hash}.pdf"
    pdf_file.write_bytes(b"%PDF-1.4 retained")
    with api._owners_lock:
        api._file_owners[file_hash] = (
            "test-user",
            time.time() - 8 * 24 * 3600,
            frozenset({"test-user"}),
        )
    try:
        with patch("src.api.api_server.PDF_STORAGE_DIR", str(tmp_path)):
            api._sweep_stale_owners()
            resp = client.get(f"/api/v1/pdf/{file_hash}")
        assert resp.status_code == 200
    finally:
        with api._owners_lock:
            api._file_owners.pop(file_hash, None)


def test_ui_temp_file_still_deleted_on_session_delete(tmp_path: Path):
    """UI 전용 임시 파일(pdf_file_path만 설정)은 세션 삭제 시 여전히 제거되어야 합니다."""
    sid = "ui-temp-sess"
    SessionManager.init_session(session_id=sid)
    temp_file = tmp_path / "ui_upload.pdf"
    temp_file.write_bytes(b"%PDF-1.4 mock")
    SessionManager.set("pdf_file_path", str(temp_file), session_id=sid)

    assert SessionManager.delete_session(sid) is True
    assert not temp_file.exists()
