"""
채팅/세션 라우트 모듈.

- POST /api/v1/query
- POST /api/v1/stream_query (SSE)
- DELETE /api/v1/session/{session_id}

공통 헬퍼는 api/_deps 를 통해 공유합니다. 테스트가 api_server 모듈
네임스페이스에서 패치하는 RAGSystem/SessionManager 는 ``_app_server_module()``
으로 호출 시점에 읽습니다(모듈 수준 import 시 순환 참조 + 패치 미적용 문제 회피).
"""

import asyncio
import logging
import time
from collections.abc import AsyncGenerator
from contextlib import suppress
from dataclasses import replace
from typing import Any, cast

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse

from api._deps import (
    MAX_QUERY_LENGTH,
    _app_server_module,
    _authorize_session,
    _bind_session_owner,
    _doc_to_source,
    _is_source_document,
    _owners_lock,
    _reject_foreign_session_owner,
    _reject_session_mismatch,
    _session_owners,
    _validate_session_id,
    get_session_context,
    verify_token,
)
from api.schemas import QueryRequest, QueryResponse
from api.sse_helpers import ServerSentEventsHandler
from api.stream_pipeline import (
    StreamChunk,
    chunk_to_stream_events,
    get_adaptive_controller,
    get_streaming_handler,
)
from common.final_answer import FinalAnswerExtractor

logger = logging.getLogger(__name__)

router = APIRouter()

# 프록시/게이트웨이 유휴 타임아웃 방지용 keepalive 간격 (초).
# nginx default: 60s, Azure APIM: ~4min; SSE comment frame `: ...\n\n`은
# EventSource가 무시하므로 클라이언트에 영향 없음.
SSE_KEEPALIVE_INTERVAL_SECONDS: float = 15.0

# OPT-2: 클라이언트 연결 끊김 확인 샘플링 간격 (청크 수).
# `Request.is_disconnected()` 는 매 호출마다 ASGI receive 채널 폴링을 수반하므로
# 토큰 청크마다 await 하면 스트리밍 루프에 고정 오버헤드가 가산된다. N청크당
# 1회로 샘플링해도 좀비 스트림 정리 목적에는 충분하며, 최대 감지 지연은
# 수 청크(전형 1초 이내)로 제한된다. SSE 프레임·배치·종료 시맨스는 불변.
DISCONNECT_CHECK_EVERY: int = 8


def _should_check_disconnect(chunk_index: int) -> bool:
    """해당 청크에서 연결 끊김을 확인할 차례인지 반환합니다."""
    return chunk_index % DISCONNECT_CHECK_EVERY == 0


def chunk_to_sse_entries(
    chunk: StreamChunk, event_counter: int
) -> tuple[list[tuple[str | None, dict[str, Any], int | None]], int]:
    """StreamChunk → SSE entry list. ``"sources"`` docs are hydrated via
    ``_doc_to_source``; all other payloads pass through verbatim."""
    entries: list[tuple[str | None, dict[str, Any], int | None]] = []
    for event in chunk_to_stream_events(chunk):
        if event.type == "sources":
            _raw_docs = event.payload.get("documents", [])
            if not isinstance(_raw_docs, (list, tuple)):
                _raw_docs = []
            payload = {
                "documents": [
                    _doc_to_source(d, max_chars=100, suffix="...")
                    for d in _raw_docs
                    if _is_source_document(d)
                ],
            }
        else:
            payload = event.payload
        entries.append((event.type, payload, event_counter))
        event_counter += 1
    return entries, event_counter


@router.post("/api/v1/query", response_model=QueryResponse)
async def query_rag(
    request: QueryRequest,
    user_id: str = Depends(verify_token),
    _session_ctx: str = Depends(get_session_context),
):
    """
    인증된 세션 컨텍스트에서 질의를 수행합니다.
    """
    srv = _app_server_module()
    if request.session_id is not None:
        _validate_session_id(request.session_id)
    sid = request.session_id or "default"
    _validate_session_id(sid)
    _reject_session_mismatch(_session_ctx, sid)
    # 유효 세션을 ContextVar에 고정: 헤더 dep가 주입한 값과 본문 sid가
    # 다르면 이후 ContextVar 기반 코드가 엉뚱한 세션을 보게 된다.
    srv.SessionManager.set_session_id(sid)
    if len(request.query) > MAX_QUERY_LENGTH:
        raise HTTPException(
            status_code=400, detail=f"질문은 {MAX_QUERY_LENGTH}자 이하여야 합니다."
        )
    # Authorization (read-only) runs before the document check so a
    # foreign-owned session fails closed with 403 whether or not it has a
    # document — checking the document first would oracle its state.
    # Claiming stays after the document check: a rejected query must not
    # reserve an unbound session for its caller.
    _authorize_session(sid, user_id)
    if srv.SessionManager.get("last_uploaded_file_name", session_id=sid) is None:
        raise HTTPException(status_code=400, detail="먼저 문서를 업로드해주세요.")
    # Claim only after the request is known to be valid; authorization above is
    # read-only, so a rejected request cannot reserve the id.
    _bind_session_owner(sid, user_id)
    srv.SessionManager.init_session(session_id=sid)

    start_time = time.time()
    try:
        # [개선] RAGSystem 클래스를 통해 통합된 인터페이스 호출 (설정 및 리소스 관리 자동화)
        rag_sys = srv.RAGSystem(session_id=sid)
        result = await rag_sys.aquery(request.query, model_name=request.model_name)

        execution_time = (time.time() - start_time) * 1000

        sources = []
        _raw_docs = result.get("relevant_docs", result.get("documents", []))
        if not isinstance(_raw_docs, (list, tuple)):
            _raw_docs = []
        for doc in _raw_docs:
            if _is_source_document(doc):
                sources.append(_doc_to_source(doc, max_chars=200, suffix="..."))

        return QueryResponse(
            answer=result["response"], sources=sources, execution_time_ms=execution_time
        )

    except asyncio.CancelledError:
        raise
    except Exception as e:
        logger.error(f"질의 오류 (Session: {sid}): {e}", exc_info=True)
        raise HTTPException(
            status_code=500, detail="질의 처리 중 오류가 발생했습니다."
        ) from e


@router.post("/api/v1/stream_query")
async def stream_query_rag(
    request: QueryRequest,
    fastapi_request: Request,
    user_id: str = Depends(verify_token),
    _session_ctx: str = Depends(get_session_context),
):
    """
    인증된 세션에 대해 실시간 스트리밍(SSE) 응답을 제공합니다.

    SSE 이벤트 타입 (7종, canonical order):
      - ``status``   → payload ``{"message": str, "node": str | None}``
      - ``message``  → payload ``{"content": str}``
      - ``thought``  → payload ``{"content": str}``
      - ``sources``  → payload ``{"documents": [...]}``
      - ``citations_add`` → payload ``{"items": [...], "base_index": int, "arr_len": int, "attempt": int}``
      - ``citations``→ payload ``{"citations": [...]}``
      - ``metrics``  → payload ``{"metrics": {...}}``
    모든 스트림은 ``event: end`` (payload ``{"status": "done"}``)로 종료됩니다.
    """
    srv = _app_server_module()
    if request.session_id is not None:
        _validate_session_id(request.session_id)
    sid = request.session_id or "default"
    _validate_session_id(sid)
    _reject_session_mismatch(_session_ctx, sid)
    # 유효 세션을 ContextVar에 고정 (query 핸들러와 동일 이유).
    srv.SessionManager.set_session_id(sid)
    if len(request.query) > MAX_QUERY_LENGTH:
        raise HTTPException(
            status_code=400, detail=f"질문은 {MAX_QUERY_LENGTH}자 이하여야 합니다."
        )
    # Owner-first, same as query_rag: the read-only authorization must
    # precede the document check or the status code oracles whether a
    # foreign session has a document. Claiming stays after the check.
    _authorize_session(sid, user_id)
    file_name = srv.SessionManager.get("last_uploaded_file_name", session_id=sid)
    if file_name is None:
        raise HTTPException(status_code=400, detail="먼저 문서를 업로드해주세요.")
    _bind_session_owner(sid, user_id)
    srv.SessionManager.init_session(session_id=sid)
    logger.debug(f"[TEST] Session ID: {sid}, last_uploaded_file_name: {file_name}")

    async def event_generator():
        logger.debug(f"[API] Streaming started for session: {sid}")

        # 구조화 출력(raw JSON)은 UI와 동일한 추출기로 final_answer만 노출한다.
        raw_json_extractor = FinalAnswerExtractor()
        last_raw_json_is_replace = False
        parsed_answer_parts: list[str] = []
        handler = get_streaming_handler()
        controller = get_adaptive_controller(client_profile="api")
        sse_handler = ServerSentEventsHandler()

        # 배치 버퍼
        batch_buffer: list[tuple[str | None, dict[str, Any], int | None]] = []
        batch_size = 10  # 10개 이벤트마다 배치 전송
        event_counter = 0
        chunk_index = 0  # OPT-2: is_disconnected 샘플링용 청크 카운터
        first_token_emitted = False

        try:
            # [개선] RAGSystem 클래스를 통해 통합된 인터페이스 호출 (설정 및 리소스 관리 자동화)
            rag_sys = srv.RAGSystem(session_id=sid)
            stream_gen = cast(
                AsyncGenerator[StreamChunk, None],
                handler.stream_graph_events(
                    await rag_sys.astream(request.query, model_name=request.model_name),
                    adaptive_controller=controller,
                ),
            )
            stream_it = stream_gen.__aiter__()
        except Exception as e:
            # fail-closed for construction: VectorStoreError 등이 astream 호출
            # 단계에서 나도 스트림을 끊지 않고 SSE [error]+[end]로 격리한다.
            logger.error(f"Streaming setup error (Session: {sid}): {e}", exc_info=True)
            yield sse_handler.format_sse_error("질의 처리 중 오류가 발생했습니다.")
            yield sse_handler.format_sse_event("end", {"status": "done"}, event_counter)
            return
        waiter: asyncio.Task[Any] | None = None

        try:
            while True:
                if waiter is None:
                    waiter = asyncio.ensure_future(anext(stream_it))
                done, _ = await asyncio.wait(
                    {waiter}, timeout=SSE_KEEPALIVE_INTERVAL_SECONDS
                )
                if not done:
                    # asyncio.wait (NOT wait_for): wait_for cancels the pending
                    # anext task -> upstream LLM stream would be cancelled on
                    # every stall. wait keeps it alive across keepalive frames.
                    # 스톨 중에도 끊김을 감지한다 — 청크가 오지 않으면 아래
                    # per-chunk 샘플링이 발화하지 못해 좀비 스트림이 LLM을
                    # 계속 붙든다. is_disconnected()는 저렴하므로 스톨 1회당
                    # 1회 호출은 무시 가능하다.
                    if await fastapi_request.is_disconnected():
                        logger.info(
                            f"[API] Client disconnected during stall, "
                            f"stopping stream: {sid}"
                        )
                        break
                    yield sse_handler.format_sse_keepalive()
                    continue
                try:
                    chunk = waiter.result()
                except StopAsyncIteration:
                    break
                waiter = None
                # 클라이언트 연결 끊김 확인 (자원 보호) — OPT-2: 매 청크가
                # 아닌 DISCONNECT_CHECK_EVERY 간격으로 샘플링.
                if _should_check_disconnect(chunk_index) and (
                    await fastapi_request.is_disconnected()
                ):
                    logger.info(f"[API] Client disconnected, stopping stream: {sid}")
                    break
                chunk_index += 1
                # 파싱으로 이미 최종 답변을 내보낸 뒤 오는 answer_replace는 같은
                # 본문을 다시 보내 고객이 두 번 누적한다. 확정분이 같으면 본문만
                # 비우고 인용 초기화 이벤트는 유지한다.
                if getattr(chunk, "is_replace", False) and chunk.content == "".join(
                    parsed_answer_parts
                ):
                    chunk = replace(chunk, content="")
                if getattr(chunk, "raw_json", False) and chunk.content:
                    delta = raw_json_extractor.feed(chunk.content)
                    parsed_answer_parts.append(delta)
                    last_raw_json_is_replace = bool(getattr(chunk, "is_replace", False))
                    chunk = replace(chunk, content=delta, raw_json=False)
                entries, event_counter = chunk_to_sse_entries(chunk, event_counter)
                batch_buffer.extend(entries)
                if chunk.status:
                    srv.SessionManager.add_status_log(chunk.status, session_id=sid)

                # [최적화] 첫 콘텐츠 토큰 이전이거나, 즉시 인지가 필요한
                # 상태/출처/사고/부분 인용 이벤트는 batch_size를 기다리지
                # 않고 즉시 플러시한다 (TTFT·체감 반응성 보존).
                has_immediate_event = any(
                    event_type in ("status", "sources", "thought", "citations_add")
                    for event_type, _, _ in entries
                )
                has_first_content = not first_token_emitted and any(
                    event_type == "message" and payload.get("content")
                    for event_type, payload, _ in entries
                )

                if (
                    has_first_content
                    or has_immediate_event
                    or len(batch_buffer) >= batch_size
                ):
                    if has_first_content:
                        first_token_emitted = True
                    yield sse_handler.format_sse_batch(batch_buffer)
                    batch_buffer.clear()
            tail_delta = raw_json_extractor.finalize()
            parsed_answer_parts.append(tail_delta)
            if tail_delta:
                tail_chunk = StreamChunk(
                    content=tail_delta,
                    chunk_index=chunk_index,
                    is_replace=last_raw_json_is_replace,
                )
                entries, event_counter = chunk_to_sse_entries(tail_chunk, event_counter)
                batch_buffer.extend(entries)
            if batch_buffer:
                yield sse_handler.format_sse_batch(batch_buffer)
                batch_buffer.clear()
            yield sse_handler.format_sse_event("end", {"status": "done"}, event_counter)
            # INVARIANT: exactly one end per stream - success path above OR error path below, never both.
        # fail-closed for the stream: any unexpected exception becomes a
        # user-visible SSE [error] event instead of breaking the response body
        # mid-stream. Broad by design; exc_info=True keeps it diagnosable.
        except Exception as e:
            logger.error(f"Streaming error (Session: {sid}): {e}", exc_info=True)
            yield sse_handler.format_sse_error("질의 처리 중 오류가 발생했습니다.")
            # 클라이언트가 [error] 후 [end]를 받아야 연결을 해제(블로킹 해제)한다.
            yield sse_handler.format_sse_event("end", {"status": "done"}, event_counter)
        finally:
            if waiter is not None and not waiter.done():
                waiter.cancel()
                # [DETERMINISTIC FIX] shield 대신 asyncio.wait를 사용하여 부모 컨텍스트 취소 여부와
                # 무관하게 waiter 태스크가 제너레이터 프레임에서 완전히 빠져나올 때까지 1초간 확정 대기
                with suppress(Exception):
                    await asyncio.wait({waiter}, timeout=1.0)
            try:
                await stream_gen.aclose()
            except Exception as e:
                logger.debug(f"[API] Stream generator cleanup completed: {e}")

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # Nginx 버퍼링 방지
        },
    )


@router.delete("/api/v1/session/{session_id}")
async def delete_session(session_id: str, user_id: str = Depends(verify_token)):
    """특정 세션의 데이터를 삭제하고 메모리를 해제합니다. (소유자만 가능)"""
    srv = _app_server_module()
    _validate_session_id(session_id)
    # Ownership is a boundary guard: reject a foreign binding before any
    # existence lookup, otherwise 403 vs 404 reveals whether an id exists.
    # This check does not claim the id, so a missing session stays unclaimed.
    _reject_foreign_session_owner(session_id, user_id)
    # Resolve the session before claiming it. A delete of a missing id must
    # return 404 without reserving that id for the caller.
    if not srv.SessionManager.session_exists(session_id):
        raise HTTPException(status_code=404, detail="세션을 찾을 수 없습니다.")
    # Authorize without claiming; the session already exists, so an unbound
    # live session stays denied and a missing id was rejected above.
    _authorize_session(session_id, user_id)
    with _owners_lock:
        _entry_before_delete = _session_owners.get(session_id)
    success = srv.SessionManager.delete_session(session_id)
    if not success:
        raise HTTPException(status_code=404, detail="세션을 찾을 수 없습니다.")
    # Pop only the exact reservation this delete acted on (round-12 pin):
    # a concurrent rebind during the delete must survive.
    with _owners_lock:
        if _session_owners.get(session_id) == _entry_before_delete:
            _session_owners.pop(session_id, None)
    return {"message": f"Session {session_id} deleted successfully"}
