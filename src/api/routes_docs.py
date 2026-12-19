"""
문서 업로드/PDF 서빙 라우트 모듈.

- POST /api/v1/upload
- GET /api/v1/pdf/{file_hash}

공통 헬퍼는 api/_deps 를 통해 공유합니다. 테스트가 api_server 모듈
네임스페이스에서 패치하는 RAGSystem/SessionManager/PDF_STORAGE_DIR/
MAX_PDF_SIZE_BYTES 는 ``_app_server_module()`` 으로 호출 시점에 읽습니다
(모듈 수준 import 시 순환 참조 + 패치 미적용 문제 회피).
"""

import asyncio
import logging
import threading
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from api._deps import (
    _app_server_module,
    _authorize_session,
    _bind_file_owner,
    _bind_session_owner,
    _clear_pending_file_bind,
    _file_owner_entry,
    _FileOwnerEntry,
    _owner_entry_is_stale,
    _release_session_owner,
    _require_file_owner,
    _resolve_pdf_path,
    _session_owner_entry,
    _undo_file_owner_bind,
    _validate_session_id,
    verify_token,
)
from common.exceptions import PDFProcessingError, VectorStoreError
from common.utils import replace_file_with_retry
from core.document_processor import compute_file_hash
from core.resource_manager import get_resource_manager

logger = logging.getLogger(__name__)

router = APIRouter()

# PDF 매직바이트: 접미사(.pdf)만 검사하면 비-PDF 바이트가 스토리지에 영속화되어
# 빌드 경로로 전달된다. 저장·바인딩 전에 매직바이트를 강제한다.
_PDF_MAGIC = b"%PDF"

# Tier1.5: 페이지 수 상한. 50MB 바이트 상한만으로는 고압축·다페이지 폭탄을
# 막지 못해 파서·FAISS·좌표캐시가 OOM된다. xref만 읽는 가벼운 검사로
# 업로드 시점에 조기 거부한다 (fail loudly, 무음 잘림 금지).
MAX_PDF_PAGES = 2000


def _ensure_valid_pdf(content: bytes, filename: str | None) -> None:
    """업로드 바이트가 PDF 매직바이트로 시작하는지 검증한다. 아니면 400을 발생시킨다."""
    if not content or not content.lstrip().startswith(_PDF_MAGIC):
        raise HTTPException(status_code=400, detail="PDF 파일만 업로드 가능합니다.")


# 동일 file_hash 경로의 동시 쓰기 경합 방지용 프로세스 내 락 테이블.
# 내용-주소 저장소는 동일 해시 → 동일 경로이므로 per-path 락 + 원자적
# 교체(tmp + os.replace)로 찢긴 읽기(torn read)를 방지한다.
# 테이블은 고정된 수의 샤드로 제한한다. 서로 다른 경로가 샤드를 공유하면
# 쓰기가 조금 더 직렬화될 뿐 상호 배제는 깨지지 않지만, 키마다 락을 무한히
# 만들면 오래 뜬 서버가 업로드 Hash 수만큼 Lock 객체를 유지한다.
_PERSIST_LOCK_SHARDS = 256
_persist_locks_guard = threading.Lock()
_persist_locks: dict[int, threading.Lock] = {}


def _persist_lock_for(key: str) -> threading.Lock:
    shard = hash(key) % _PERSIST_LOCK_SHARDS
    with _persist_locks_guard:
        lock = _persist_locks.get(shard)
        if lock is None:
            lock = threading.Lock()
            _persist_locks[shard] = lock
        return lock


def persist_pdf_atomically(persisted_path: Path, content: bytes) -> None:
    """PDF 바이트를 원자적으로 영속화한다.

    ``Path.write_bytes``는 제자리 절단+쓰기라서 동시 리더(빌드 파이프라인)가
    부분 바이트를 읽을 수 있다. 고유 임시파일에 쓴 뒤 ``os.replace``로
    원자 교체하면 리더는 항상 완전한 구버전 또는 완전한 신버전만 본다.
    """
    persisted_path.parent.mkdir(parents=True, exist_ok=True)
    with _persist_lock_for(str(persisted_path)):
        tmp_path = persisted_path.with_name(
            f"{persisted_path.name}.{uuid.uuid4().hex}.tmp"
        )
        try:
            tmp_path.write_bytes(content)
            replace_file_with_retry(tmp_path, persisted_path)
        finally:
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except OSError:
                logger.debug("Temp file cleanup failed", exc_info=True)


@router.post("/api/v1/upload")
async def upload_document(
    file: UploadFile = File(...),
    session_id: str = Form("default"),
    embedding_model: str | None = Form(None),
    user_id: str = Depends(verify_token),
):
    """
    인증된 사용자의 PDF 문서를 업로드하고 해당 세션에 인덱싱합니다.
    """
    srv = _app_server_module()
    _validate_session_id(session_id)

    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="PDF 파일만 업로드 가능합니다.")

    # Validate the body before claiming the session. A rejected upload must not
    # bind an unbound session or create one that evicts another user's session
    # when the active-session limit is reached.
    content = b""
    total = 0
    while chunk := await file.read(1024 * 1024):  # 1MB 청크
        total += len(chunk)
        if total > srv.MAX_PDF_SIZE_BYTES:
            raise HTTPException(
                status_code=413, detail="파일 크기가 50MB를 초과합니다."
            )
        content += chunk
    # [입력 검증] 저장·소유권 바인딩 전에 실제 PDF인지 검증한다.
    # 검증 실패 시 스토리지/레지스트리를 오염시키지 않고 400으로 거부한다.
    _ensure_valid_pdf(content, file.filename)
    # Tier1.5: 페이지 수 상한 검사. 파싱 불가(None)는 구조가 깨진 PDF이므로
    # 여기서 확정 거부한다 — 빌드 단계까지 흘려보내면 세션 점유와 스토리지
    # 영속화가 먼저 일어나고, 실패가 500으로 노출된다.
    from common.pdf_utils import get_pdf_page_count_from_bytes

    page_count = get_pdf_page_count_from_bytes(content)
    if page_count is None:
        raise HTTPException(
            status_code=400,
            detail="손상되었거나 읽을 수 없는 PDF 파일입니다.",
        )
    if page_count > MAX_PDF_PAGES:
        raise HTTPException(
            status_code=413,
            detail=f"PDF 페이지 수가 상한({MAX_PDF_PAGES})을 초과합니다.",
        )

    # 다른 사용자가 소유한 세션으로의 업로드를 차단 (교차 사용자 내용 주입 방지).
    # Authorization is read-only; the claim below is the only mutation, so a
    # rejected upload cannot reserve the session.
    _authorize_session(session_id, user_id)
    # Snapshot pre-upload ownership so a build-stage rejection below can
    # undo exactly what this request created (claim, session state,
    # persisted file) without touching pre-existing state. A stale
    # (generation-moved) reservation counts as no claim: this request's
    # bind will replace it, so rollback must undo that replacement
    # (round-6 interrogate pin). Session existence is checked directly —
    # a stale entry can exist with no live session behind it.
    _entry_before = _session_owner_entry(session_id)
    claimed_by_me = _entry_before is None or _owner_entry_is_stale(
        session_id, _entry_before
    )
    _exists_fn = getattr(srv.SessionManager, "session_exists", None)
    session_existed_before = (
        bool(_exists_fn(session_id)) if callable(_exists_fn) else not claimed_by_me
    )

    file_hash: str | None = None
    persisted_path: Path | None = None
    persisted_existed = False
    file_owner_snapshot: _FileOwnerEntry | None = None
    file_bind_attempted = False
    # The exact reservation returned by the bind. Cleanup must not release a
    # newer same-user rebind that races this request's build.
    claim_snapshot: tuple[str, float, int] | None = None

    def _discard_failed_upload() -> None:
        """Undo exactly what this request created after a build failure.

        Best-effort: a cleanup failure must never mask the original
        exception or its JSON error mapping.
        """
        try:
            if file_hash is not None and file_bind_attempted:
                _undo_file_owner_bind(file_hash, user_id, file_owner_snapshot)
            # Unlink only when no other user owns the same content hash
            # (round-11 pin): a concurrent uploader of identical bytes may
            # have persisted the same path after our snapshot.
            if persisted_path is not None and not persisted_existed:
                _remaining_owner = (
                    _file_owner_entry(file_hash) if file_hash is not None else None
                )
                if _remaining_owner is None:
                    persisted_path.unlink(missing_ok=True)
        except Exception:
            logger.warning(
                "실패한 업로드 파일 정리 실패: %s", persisted_path, exc_info=True
            )
        try:
            # Only delete when this request still owns the exact reservation
            # it installed. A concurrent same-user rebind must survive this
            # failed upload (round-4 interrogate pin and the owner-release
            # rule).
            unbound = (
                _release_session_owner(session_id, claim_snapshot)
                if claim_snapshot is not None
                else False
            )
            if unbound and not session_existed_before:
                srv.SessionManager.delete_session(session_id)
        except Exception:
            logger.warning("실패한 업로드 소유권 정리 실패", exc_info=True)

    try:
        # [TOCTOU 방지] 소유권 바인딩은 저장·세션 생성 전에 수행한다.
        # 첫 업로드가 진행되는 동안 다른 사용자의 동일 세션 업로드가 교차 주입되는
        # 경합은 first-wins 바인딩으로 차단한다. 바인딩·초기화도 try 안에 두어
        # 실패 시 _discard_failed_upload 정리와 JSON 500 변환을 보장한다.
        claim_snapshot = _bind_session_owner(session_id, user_id)
        srv.SessionManager.init_session(session_id=session_id)
        # PDF를 file_hash 기반 스토리지에 영구 보존 (PDF 서빙 + 좌표 하이드레이션용)
        file_hash = compute_file_hash("", data=content)
        # [TOCTOU 방지] 파일 소유권 바인딩을 파일 저장 직전으로 이동.
        # Snapshot first so a later failure restores pre-existing
        # ownership exactly instead of stripping the uploader's share.
        file_owner_snapshot = _file_owner_entry(file_hash)
        file_bind_attempted = True
        _bind_file_owner(file_hash, user_id)
        storage = Path(srv.PDF_STORAGE_DIR)
        storage.mkdir(parents=True, exist_ok=True)
        persisted_path = storage / f"{file_hash}.pdf"
        persisted_existed = persisted_path.exists()
        # 이벤트 루프 블로킹 방지를 위해 worker 스레드로 오프로드
        await asyncio.to_thread(persist_pdf_atomically, persisted_path, content)
        # File landed: the bind is no longer in-flight, so the stale-owner
        # sweeper may treat a later missing file as stale again (round-15).
        _clear_pending_file_bind(file_hash)

        # [수정] 동적으로 결정된 임베딩 모델 사용 (모델 로딩은 무거우므로 스레드 유지)
        embedder = await get_resource_manager().get_embedder_for_session(
            session_id, embedding_model
        )

        # Publish the upload identity BEFORE the build (speculative pre-publish,
        # same contract the UI fast-path uses). pdf_library_path must be set
        # with pdf_file_path so a rejected/failed build's session cleanup does
        # not delete a content-addressed library file shared with other owners.
        srv.SessionManager.set(
            "last_uploaded_file_name", file.filename, session_id=session_id
        )
        srv.SessionManager.set("file_hash", file_hash, session_id=session_id)
        srv.SessionManager.set(
            "pdf_file_path", str(persisted_path), session_id=session_id
        )
        srv.SessionManager.set(
            "pdf_library_path", str(persisted_path), session_id=session_id
        )

        # [중요] RAGSystem 클래스를 통해 세션 격리 보장
        rag_sys = srv.RAGSystem(session_id=session_id)
        # Pin the exact embedder passed to the build. A model-name pin can
        # target the default while the session uses a different embedder.
        async with get_resource_manager().use_embedder(embedder=embedder):
            msg, cache_used = await rag_sys.build_pipeline(
                file_path=str(persisted_path),
                file_name=file.filename,
                embedder=embedder,
            )

        # The viewer caches total_pages per document; a replaced document
        # must not inherit the previous file's page count (round-6 pin).
        _sm_delete = getattr(srv.SessionManager, "delete", None)
        if callable(_sm_delete):
            _sm_delete("total_pages", session_id=session_id)
            _sm_delete("total_pages_file_hash", session_id=session_id)
        logger.info(
            f"[API] 문서 인덱싱 완료: {file.filename} (Session: {session_id}, Cache: {cache_used})"
        )

        return {
            "message": msg,
            "filename": file.filename,
            "session_id": session_id,
            "cache_used": cache_used,
            "file_hash": file_hash,
        }

    except VectorStoreError as e:
        logger.error(
            f"업로드 인덱스 생성 실패 (Session: {session_id}): {e}", exc_info=True
        )
        _discard_failed_upload()
        raise HTTPException(
            status_code=500, detail="문서 업로드 처리 중 오류가 발생했습니다."
        ) from e
    except PDFProcessingError as e:
        # Definitive parse/extraction failure of the uploaded bytes is a
        # client error, not a server fault.
        logger.error(
            f"업로드 PDF 처리 실패 (Session: {session_id}): {e}", exc_info=True
        )
        _discard_failed_upload()
        raise HTTPException(
            status_code=400,
            detail="손상되었거나 읽을 수 없는 PDF 파일입니다.",
        ) from e
    except (OSError, ValueError) as e:
        logger.error(f"업로드 오류 (Session: {session_id}): {e}", exc_info=True)
        _discard_failed_upload()
        raise HTTPException(
            status_code=500, detail="문서 업로드 처리 중 오류가 발생했습니다."
        ) from e
    except asyncio.CancelledError:
        _discard_failed_upload()
        raise
    except HTTPException:
        # Claim rejection (403) and other deliberate HTTP errors must
        # propagate as-is, not be masked as a 500 by the rollback below
        # (round-4 interrogate pin).
        raise
    except Exception as e:
        # Never leak a bare plaintext 500 from the build stage.
        logger.error(f"업로드 오류 (Session: {session_id}): {e}", exc_info=True)
        _discard_failed_upload()
        raise HTTPException(
            status_code=500, detail="문서 업로드 처리 중 오류가 발생했습니다."
        ) from e


@router.get("/api/v1/pdf/{file_hash}")
async def serve_pdf(
    file_hash: str,
    user_id: str = Depends(verify_token),
) -> FileResponse:
    """file_hash로 저장된 PDF 문서를 반환합니다.

    브라우저 PDF 뷰어에서 #page=N 으로 페이지 이동을 지원합니다.
    인증이 필요하며, 경로 주입 공격을 방지합니다.
    """
    # owner-first: 존재 여부(resolve 404)보다 소유권(403)을 먼저 검사한다.
    # resolve-first 순서는 유효 토큰 보유자에게 임의 file_hash의 존재 여부를
    # 404/403 차분으로 노출하는 오라클이 된다. 타인·미등록 파일은 존재 여부와
    # 무관하게 일률 403으로 응답해 열거를 차단한다.
    _require_file_owner(file_hash, user_id)
    pdf_path = _resolve_pdf_path(file_hash)
    if pdf_path is None:
        raise HTTPException(status_code=404, detail="PDF 문서를 찾을 수 없습니다.")
    return FileResponse(
        str(pdf_path),
        media_type="application/pdf",
        filename=pdf_path.name,
        content_disposition_type="inline",
    )
