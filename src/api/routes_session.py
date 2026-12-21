"""세션 인트로스펙션 라우트 (읽기 전용).

- GET /api/v1/session/{session_id}/documents     문서 풀 목록
- GET /api/v1/session/{session_id}/messages      대화 이력
- GET /api/v1/session/{session_id}/build-progress 빌드 진행 상태
- GET /api/v1/models                             Ollama 모델 목록

세션 엔드포인트는 delete_session과 동일한 읽기 전용 승인 순서를 따른다:
검증 → 외부 소유자 거부(존재 옐로 없음) → 미존재 404 → 승인(클레임 없음).
읽기는 예약이 아니므로 이 모듈은 세션 소유권을 클레임하지 않는다
(RULES: session-authorization is read-only; claiming is a separate step).
"""

import asyncio
import logging

from fastapi import APIRouter, Depends, HTTPException

from api._deps import (
    _app_server_module,
    _authorize_session,
    _reject_foreign_session_owner,
    _validate_session_id,
    verify_token,
)
from api.schemas import (
    BuildProgressResponse,
    ChatMessageRecord,
    DocumentListResponse,
    DocumentPoolEntry,
    MessageListResponse,
    ModelListResponse,
)

logger = logging.getLogger(__name__)

router = APIRouter()


def _authorize_read(session_id: str, user_id: str) -> None:
    """읽기 전용 세션 승인 전주 (delete_session과 동일 순서, 클레임 없음).

    외부 바인딩을 존재 확인 전에 거부해 403/404 존재 옐로를 막고, 살아 있는
    미바인딩 세션(예: UI 세션)은 403으로 거부한다. 승인 후에도 레지스트리를
    건드리지 않는다 — 읽기가 세션 id를 예약하지 않는다.
    """
    _validate_session_id(session_id)
    _reject_foreign_session_owner(session_id, user_id)
    srv = _app_server_module()
    if not srv.SessionManager.session_exists(session_id):
        raise HTTPException(status_code=404, detail="세션을 찾을 수 없습니다.")
    _authorize_session(session_id, user_id)


def _optional_str(value: object) -> str | None:
    text = str(value).strip() if isinstance(value, str) else ""
    return text or None


def _optional_positive_int(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if value > 0 else None


@router.get(
    "/api/v1/session/{session_id}/documents",
    response_model=DocumentListResponse,
)
async def list_session_documents(session_id: str, user_id: str = Depends(verify_token)):
    """세션 문서 풀을 나열한다 (소유자만)."""
    _authorize_read(session_id, user_id)
    srv = _app_server_module()
    pool = srv.SessionManager.get_doc_pool(session_id=session_id) or []
    active_hash = str(srv.SessionManager.get("file_hash", session_id=session_id) or "")
    documents: list[DocumentPoolEntry] = []
    for entry in pool:
        if not isinstance(entry, dict):
            continue
        file_hash = str(entry.get("file_hash") or "")
        if not file_hash:
            continue
        documents.append(
            DocumentPoolEntry(
                file_hash=file_hash,
                file_name=_optional_str(entry.get("file_name")),
                total_pages=_optional_positive_int(entry.get("total_pages")),
                ready=bool(entry.get("ready")),
                active=file_hash == active_hash,
            )
        )
    return DocumentListResponse(session_id=session_id, documents=documents)


@router.get(
    "/api/v1/session/{session_id}/messages",
    response_model=MessageListResponse,
)
async def list_session_messages(session_id: str, user_id: str = Depends(verify_token)):
    """대화 이력을 나열한다 (소유자만, 스칼라 투영만 노출)."""
    _authorize_read(session_id, user_id)
    srv = _app_server_module()
    raw_messages = srv.SessionManager.get_messages(session_id=session_id) or []
    messages: list[ChatMessageRecord] = []
    for msg in raw_messages:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        if not isinstance(role, str) or not role:
            continue
        timestamp = msg.get("timestamp")
        error = msg.get("error")
        messages.append(
            ChatMessageRecord(
                msg_id=str(msg.get("msg_id") or ""),
                role=role,
                content=str(msg.get("content") or ""),
                msg_type=str(msg.get("msg_type") or "general"),
                timestamp=(
                    timestamp
                    if isinstance(timestamp, (int, float))
                    and not isinstance(timestamp, bool)
                    else None
                ),
                error=error if isinstance(error, str) else None,
                cancelled=bool(msg.get("cancelled", False)),
            )
        )
    return MessageListResponse(session_id=session_id, messages=messages)


@router.get(
    "/api/v1/session/{session_id}/build-progress",
    response_model=BuildProgressResponse,
)
async def get_session_build_progress(
    session_id: str, user_id: str = Depends(verify_token)
):
    """문서 분석 빌드 진행 상태를 반환한다 (소유자만)."""
    _authorize_read(session_id, user_id)
    srv = _app_server_module()
    building = bool(
        srv.SessionManager.get("is_building_rag", False, session_id=session_id)
    )
    state = srv.SessionManager.get_build_state(session_id=session_id)
    if state is None:
        return BuildProgressResponse(
            session_id=session_id, building=building, phase="idle", pct=0
        )
    return BuildProgressResponse(
        session_id=session_id,
        building=building,
        phase=str(state.phase),
        pct=int(state.pct),
        file_name=_optional_str(state.file_name),
        cache_used=state.cache_used,
        error=state.error if isinstance(state.error, str) else None,
        attempt=int(state.attempt),
        started_at=state.started_at,
        finished_at=state.finished_at,
    )


@router.get("/api/v1/models", response_model=ModelListResponse)
async def list_models(user_id: str = Depends(verify_token)):
    """Ollama 모델 목록을 반환한다 (인증된 사용자 전체, 읽기 전용).

    세션 소유권과 무관한 배포 수준 정보다. 목록 해석은 non-blocking 캐시
    경로만 쓰고 첫 호출의 무거운 import가 이벤트 루프를 막지 않도록
    스레드로 오프로드한다.
    """
    from core._loaders import resolve_available_models_for_ui

    models, reachable = await asyncio.to_thread(resolve_available_models_for_ui)
    return ModelListResponse(models=list(models), ollama_reachable=bool(reachable))
