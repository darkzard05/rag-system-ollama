"""
스트리밍 응답 소비·업데이트 컴포넌트 (Phase 2B facade).

Public facade for ``streaming_core`` — re-exports all merged symbols for
backward compatibility and owns the UI-layer concerns that belong outside
the pure-logic core:

- ``consume_stream_into_message``: synchronously drains ``stream_chunks``
  inside a single script run and persists the assistant message.
- ``friendly_error_message`` / ``FriendlyError``: structured error mapping.
- ``_finalize_pdf_side_effects``: post-turn PDF annotation hydration.
"""

import logging
import time
import uuid
from collections.abc import Callable
from typing import Any

from api.stream_pipeline import chunk_to_stream_events
from common.utils import (
    doc_stable_id,
    extract_annotations_from_docs,
)
from core.session import SessionManager
from ui.components.chat_references import is_ghost_state
from ui.components.common import format_chat_display_text
from ui.components.reference_plan import (
    adopt_prewarmed_annotations,
    captured_prewarm_file_hash,
    captured_prewarm_generation,
    captured_prewarm_pdf_path,
    discard_reference_plan,
    note_stream_references,
)

# --- Phase 2B: consolidated core lives in streaming_core.py ---
# Re-export every merged name so all ``from ui.components.streaming import …``
# paths (including chat.py, tests, and the old sibling-module stubs) keep
# working unchanged.
from ui.components.streaming_core import (
    _AUX_STATE_KEY,
    _build_process,
    _clear_aux_state,
    _content_generator,
    _extract_final_answer_delta,
    _FinalAnswerExtractor,
    _generation_unchanged,
    _merge_citations_add_payload,
    _recover_final_answer,
    _safe_session_generation,
    _target_message_dict,
    _write_aux_state,
    stream_chunks,
    stream_content,
)
from ui.strings import t

__all__ = [
    "_AUX_STATE_KEY",
    "_ERROR_SIGNATURES",
    "_build_process",
    "_clear_aux_state",
    "_content_generator",
    "_extract_final_answer_delta",
    "_FinalAnswerExtractor",
    "_finalize_pdf_side_effects",
    "_recover_final_answer",
    "_target_message_dict",
    "_write_aux_state",
    "FriendlyError",
    "consume_stream_into_message",
    "friendly_error_message",
    "stream_chunks",
    "stream_content",
]

logger = logging.getLogger(__name__)

_GENERIC_STREAMING_MSG = "An error occurred while generating the answer."

# 원시 예외 서명 → (i18n 키, 재시도 가능 여부) 매핑. cause 텍스트는 활성 로케일로
# t()가 호출 시점에 해석한다(단일 언어 하드코딩 금지 — F5 i18n 우회 수정).
# (signature_substring, cause_i18n_key, retryable)
_ERROR_SIGNATURES: tuple[tuple[str, str, bool], ...] = (
    ("connection refused", "stream_err_ollama", True),
    ("connection reset", "stream_err_ollama", True),
    ("cannot connect", "stream_err_ollama", True),
    ("failed to connect", "stream_err_ollama", True),
    ("max retries exceeded", "stream_err_ollama", True),
    ("연결할 수 없", "stream_err_ollama", True),
    ("timed out", "stream_err_timeout", True),
    ("timeout", "stream_err_timeout", True),
    ("시간이 초과", "stream_err_timeout", True),
    # Hard-ceiling raise words it "타임아웃이 초과", not "시간이 초과".
    ("타임아웃", "stream_err_timeout", True),
    ("동시 스트림 실행 한도", "stream_err_concurrency", True),
    ("cancelled", "stream_err_stopped", False),
    ("invalid pdf", "stream_err_invalid_pdf", False),
    ("pdf", "stream_err_pdf", True),
    ("embedding", "stream_err_embedding", True),
    ("memory", "stream_err_memory", False),
)


def _stream_error_texts() -> dict[str, str]:
    """Cause text per signature key for the ACTIVE language.

    Literal ``t()`` calls keep the i18n AST gate green; the dict is built at
    call time (not import) so a language switch takes effect immediately.
    """
    return {
        "stream_err_ollama": t("stream_err_ollama"),
        "stream_err_timeout": t("stream_err_timeout"),
        "stream_err_concurrency": t("stream_err_concurrency"),
        "stream_err_stopped": t("stream_err_stopped"),
        "stream_err_invalid_pdf": t("stream_err_invalid_pdf"),
        "stream_err_pdf": t("stream_err_pdf"),
        "stream_err_embedding": t("stream_err_embedding"),
        "stream_err_memory": t("stream_err_memory"),
        "stream_err_generic": t("stream_err_generic"),
    }


class FriendlyError(dict[str, Any]):
    """Structured error with cause, retryability, and CTA info.

    Behaves like a dict but also has a .message property for backward compat.
    When cast to str (via str() or f-string), returns the user-facing message.
    """

    def __init__(
        self,
        *,
        message: str,
        cause: str = "",
        retryable: bool = True,
        cta: list[str] | None = None,
    ):
        super().__init__(
            message=message, cause=cause, retryable=retryable, cta=cta or []
        )

    @property
    def message(self) -> str:
        return self["message"]

    def __str__(self) -> str:
        return str(self["message"])

    def __repr__(self) -> str:
        return f"FriendlyError({self['message']!r})"

    def __eq__(self, other: object) -> bool:
        if isinstance(other, str):
            return self["message"] == other
        return super().__eq__(other)

    def __contains__(self, item: object) -> bool:
        """Support 'substring in FriendlyError(...)' — checks message text."""
        if isinstance(item, str):
            return item in self["message"]
        return super().__contains__(item)

    def lower(self) -> str:
        """Support FriendlyError(...).lower() — returns lowercase message."""
        return self["message"].lower()


def friendly_error_message(exc: Exception) -> FriendlyError:
    """Map raw exception to structured user-friendly error. Never exposes stack traces."""
    text = str(exc).lower()
    texts = _stream_error_texts()
    for signature, cause_key, retryable in _ERROR_SIGNATURES:
        if signature in text:
            cause = texts.get(cause_key, texts["stream_err_generic"])
            cta = ["Retry"] if retryable else []
            return FriendlyError(
                message=cause, cause=cause, retryable=retryable, cta=cta
            )
    return FriendlyError(
        message=texts["stream_err_generic"],
        cause=str(exc)[:200],
        retryable=True,
        cta=["Retry", "New Chat"],
    )


def _finalize_pdf_side_effects(sid: str, msg_id: str) -> None:
    """완료된 스트리밍 턴의 PDF 주석을 반영합니다 (논블로킹).

    렌더 스레드를 절대 막지 않는다: prewarm 적중 시에만 즉시
    ``pdf_annotations`` 를 set하고, miss/pending이면 백그라운드 추출을
    보장한 뒤 즉시 리턴한다. 늦게 도착한 주석은 done 콜백이 채우며 뷰어
    fragment가 다음 실행에서 표시한다. tail 체감 지연 제거용.
    """
    # 문서가 로드되지 않은 세션은 스킵 (저비용 가드)
    if not SessionManager.get("pdf_file_path", "", sid):
        return

    documents: list[Any] = []
    citations: list[dict[str, Any]] = []
    has_error = False
    with SessionManager._session_lock_ctx(sid):
        state = SessionManager._fallback_sessions.get(sid)
        if state is None:
            return
        for msg in state["messages"]:
            if msg.get("msg_id") == msg_id:
                has_error = bool(msg.get("error"))
                documents = msg.get("documents") or []
                citations = msg.get("citations") or []
                break

    # 오류 턴 또는 문서 없음 → 주석 생략
    if has_error:
        # Drop the turn's active plan so the already-submitted prewarm
        # callback cannot hydrate annotations for this error turn. If the
        # extraction already completed mid-stream (before the error was
        # persisted), it stamped pdf_annotations with the submitted hash;
        # clear exactly that stamp.
        submitted_hash = captured_prewarm_file_hash(documents) if documents else None
        discard_reference_plan(sid, msg_id)
        if submitted_hash is not None:
            current = SessionManager.get("pdf_annotations", None, sid)
            # Clear only annotations THIS turn hydrated (round-8 pin):
            # a previous successful turn's same-document highlights are
            # tagged with its own msg_id (or untagged adopt writes) and
            # must survive this error turn's finalize.
            if (
                isinstance(current, dict)
                and current.get("file_hash") == submitted_hash
                and current.get("annotations")
                and current.get("msg_id") == msg_id
            ):
                SessionManager.set("pdf_annotations", [], sid)
        return
    if not documents:
        return

    try:
        _t0 = time.perf_counter()
        # 문서 기준 prewarm 적중 시 재사용한다. 증분 인용 도착으로 citations
        # 서명이 바뀌어도 문서는 동일하므로 적중한다 (문서기준 매칭).
        # fitz 호출은 세션 락 밖. miss/pending이면 동기 폴백 없이 백그라운드에
        # 맡기고 즉시 리턴한다 (렌더 스레드 논블로킹).
        # adopt가 성공하면 레지스트리의 제출 시점 해시도 제거된다. 스트리밍 중
        # 새 PDF가 업로드됐어도 이전 좌표를 새 해시로 스탬프하지 않도록 먼저 읽는다.
        submitted_hash = captured_prewarm_file_hash(documents)
        submitted_pdf_path = captured_prewarm_pdf_path(sid, msg_id)
        submitted_generation = captured_prewarm_generation(sid, msg_id)
        annotations: list[dict[str, Any]] | None = adopt_prewarmed_annotations(
            sid, msg_id, documents, citations
        )
        _prewarmed = annotations is not None
        if annotations is None:
            # Document replaced since submission: re-noting the persisted
            # old documents would stamp their coordinates under the new
            # document's hash (round-6 interrogate pin). The adopt miss
            # above already covers hash-change rejection; do not re-arm.
            current_hash = SessionManager.get("file_hash", None, sid)
            if (
                submitted_hash is not None
                and current_hash is not None
                and submitted_hash != current_hash
            ):
                logger.info(
                    "[PERF] pdf finalize took %.3fs (%d docs, deferred,"
                    " cache_hit=%s, prewarmed=%s) doc-replaced-skip",
                    time.perf_counter() - _t0,
                    len(documents),
                    False,
                    _prewarmed,
                )
                return
            # 백그라운드 추출 보장 (이미 제출된 future가 있으면 재사용) 후 리턴.
            # done 콜백이 완료 시 pdf_annotations를 채운다.
            note_stream_references(
                sid,
                msg_id,
                documents,
                citations,
                extractor=extract_annotations_from_docs,
                turn_generation=submitted_generation,
            )
            logger.info(
                "[PERF] pdf finalize took %.3fs (%d docs, deferred,"
                " cache_hit=%s, prewarmed=%s)",
                time.perf_counter() - _t0,
                len(documents),
                False,
                _prewarmed,
            )
            return
        _cache_hit = bool(
            documents
            and all(
                ((getattr(d, "metadata", {}) or {}).get("page_coords"))
                or ((getattr(d, "metadata", {}) or {}).get("word_coords"))
                for d in documents
            )
        )
        logger.info(
            "[PERF] pdf finalize took %.3fs (%d docs, %d annotations,"
            " cache_hit=%s, prewarmed=%s)",
            time.perf_counter() - _t0,
            len(documents),
            len(annotations),
            _cache_hit,
            _prewarmed,
        )
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        logger.exception(f"[STREAMING] PDF 주석 추출 실패: {exc}")
        return
    if submitted_hash is None:
        # No submission-time hash was captured: only stamp the current
        # hash when the document pointer is unchanged since submission —
        # a replaced document must not inherit these coordinates
        # (round-3 interrogate pin).
        current_pdf_path = SessionManager.get("pdf_file_path", None, sid)
        if submitted_pdf_path is not None and current_pdf_path != submitted_pdf_path:
            logger.debug("[STREAMING] 문서 교체 후 주석 스탬프 생략")
            return
        submitted_hash = SessionManager.get("file_hash", None, sid)
        if submitted_hash is None:
            return
    SessionManager.set(
        "pdf_annotations",
        {
            "file_hash": submitted_hash,
            "annotations": annotations,
        },
        sid,
    )

    # 자동 페이지 점프 제거 (uiux-fix-p1 INT-1) — 사용자 발의 없는 화면 이동 금지.
    # 답변 완료 시 pdf_target_page/current_page를 자동 세팅하지 않는다.
    # 수동 점프는 chat.py 참조 버튼이 pdf_target_page(source="manual")로 처리한다.


def consume_stream_into_message(
    sid: str,
    query: str,
    model_name: str,
    *,
    msg_id: str | None = None,
    on_chunk: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any] | None:
    """위젯 없이 ``stream_chunks``를 동기 소비해 메시지를 영속화한다.

    순수 로직 코어: 백그라운드 스레드 없이 단일 호출 안에서 청크를 순회하며
    본문(raw_json 시 final_answer만 추출), thought/documents/metrics/citations
    를 누적하고, 완료 시 어시스턴트 메시지(content)를 SessionManager에
    영속화한다. UI 렌더는 ``on_chunk`` 콜백(라이브 렌더 셸: ``_run_active_
    stream_in_timeline``)과 단위 테스트가 동일 코어를 재사용한다.

    ``msg_id``가 주어지면 새 uuid를 만들지 않고 해당 메시지를 플레이스홀더/
    최종 영속화에 재사용한다. 플레이스홀더는 기존 메시지가 ``streaming``
    타입이면 ``streaming``을 유지해 타임라인의 스트리밍 브랜치와 일관되게
    하며, 최종 영속화 시 ``general``로 전환한다. ``msg_id``가 없으면 기존
    동작(자체 uuid + general 플레이스홀더)을 유지한다.

    ``on_chunk``: 처리된 각 청크 직후 및 스트림 종료 시(최종 스냅샷) 1회
    추가 호출되며, ``{"accumulated", "thought", "documents", "metrics",
    "citations", "process_steps", "cancelled", "has_ghost", "ghost_msg_id",
    "ghost_ts"}`` 형식의 스냅샷 dict를 받는다. ``has_ghost``는 문서 도착+
    인용 미도착 구간의 고스트 선행 렌더 플래그이며, 영속 메시지에는
    기록되지 않는다. 렌더/위젯 코드는 코어에 두지 않는다(on_chunk가
    유일한 접합부).

    반환: 영속화된 어시스턴트 메시지 dict (실패 시 error 필드 포함).
    """
    resolved_id: str = msg_id or str(uuid.uuid4())
    # Bind this turn's prewarm hydration to the generation at consume
    # start: late events from this worker after a conversation reset must
    # not re-capture the post-reset generation (round-2 interrogate pin).
    stream_generation = _safe_session_generation(sid)
    _acquire_turn = getattr(SessionManager, "_acquire_generation_turn", None)
    if callable(_acquire_turn):
        _acquire_turn(sid)

    def _finish_generation_turn() -> None:
        # Clear the generating flags only when no other turn is in flight
        # (round-12 pin): the first finisher must not idle the session
        # while a concurrent turn is still running. Fake session managers
        # without the refcount fall back to the pre-refcount behavior.
        _release_turn = getattr(SessionManager, "_release_generation_turn", None)
        if callable(_release_turn):
            _release_turn(sid)
        _is_active = getattr(SessionManager, "generation_turn_active", None)
        if not callable(_is_active) or not _is_active(sid):
            SessionManager.set("is_generating_answer", False, session_id=sid)
            SessionManager.set("generation_cancel", False, session_id=sid)

    # 플레이스홀더 타입 결정: 호출자가 전달한 기존 메시지가 streaming이면
    # streaming을 유지한다(타임라인 스트리밍 브랜치 일관성). 그 외에는
    # 기존 동작과 동일하게 general.
    placeholder_type = "general"
    if msg_id is not None:
        existing = _target_message_dict(sid, resolved_id)
        if existing is not None and existing.get("msg_type") == "streaming":
            placeholder_type = "streaming"

    SessionManager.add_message(
        role="assistant",
        content="",
        msg_type=placeholder_type,
        msg_id=resolved_id,
        thought="",
        documents=[],
        metrics={},
        citations=[],
        processed_content=None,
        session_id=sid,
    )

    accumulated = ""
    thought = ""
    documents: list[Any] = []
    metrics: dict[str, Any] = {}
    citations: list[dict[str, Any]] = []
    process_steps: list[str] = []
    raw_json_extractor = _FinalAnswerExtractor()
    _ghost_logged = False
    incr_citations: list[dict[str, Any]] = []
    incr_attempt: int | None = None
    # Documents are replaced only on `sources` events. Reuse their stable-id
    # set across citation events instead of rehashing every page_content.
    valid_ids: set[str] | None = None

    def _emit(cancelled: bool) -> None:
        if on_chunk is not None:
            has_ghost = is_ghost_state(documents, citations)
            on_chunk(
                {
                    "accumulated": accumulated,
                    "thought": thought,
                    "documents": documents,
                    "metrics": metrics,
                    "citations": citations,
                    "process_steps": list(process_steps),
                    "cancelled": cancelled,
                    "has_ghost": has_ghost,
                    "ghost_msg_id": resolved_id,
                    "ghost_ts": time.perf_counter() if has_ghost else None,
                }
            )

    try:
        for chunk in stream_chunks(query, model_name, sid):
            # 사용자 중단 요청 감지 → 누적된 부분 콘텐츠를 그대로 확정.
            if SessionManager.get("generation_cancel", False, session_id=sid):
                logger.info("[CHAT] 사용자가 답변 생성을 중단했습니다.")
                break
            if chunk.content:
                # content는 raw_json/final_answer 처리 때문에
                # chunk.content로 직접 누적한다 (message 이벤트는 SSE 경로
                # 전용; 여기선 누적 목적으로만 사용).
                if getattr(chunk, "is_replace", False):
                    # 재생성 확정 본문은 누적분을 대체한다 (중복 방지).
                    # 인용도 확정분 기준으로 재설정한다 — JSON 복구 실패로
                    # 빈 배열이 오면 1차 패스의 인용이 남지 않아야 한다.
                    raw_json_extractor = _FinalAnswerExtractor()
                    accumulated = chunk.content
                    citations = list(chunk.citations or [])
                    incr_citations = list(citations)
                elif getattr(chunk, "raw_json", False):
                    delta = raw_json_extractor.feed(chunk.content)
                    accumulated += delta
                else:
                    accumulated += chunk.content
            for ev in chunk_to_stream_events(chunk):
                if ev.type == "status":
                    step = ev.payload["message"]
                    if not process_steps or process_steps[-1] != step:
                        process_steps.append(step)
                elif ev.type == "thought":
                    thought += ev.payload["content"]
                elif ev.type == "sources":
                    if ev.payload["documents"]:
                        documents = ev.payload["documents"]
                        valid_ids = (
                            {doc_stable_id(d) for d in documents} if documents else None
                        )
                        if not citations and not _ghost_logged:
                            _ghost_logged = True
                            logger.info(
                                "[GHOST] ghost snapshot msg_id=%s (%d docs)",
                                resolved_id,
                                len(documents),
                            )
                        note_stream_references(
                            sid,
                            resolved_id,
                            documents,
                            citations,
                            extractor=extract_annotations_from_docs,
                            turn_generation=stream_generation,
                        )
                elif ev.type == "metrics":
                    metrics = ev.payload["metrics"]
                elif ev.type == "citations":
                    citations = ev.payload["citations"]
                    incr_citations = list(citations)
                    note_stream_references(
                        sid,
                        resolved_id,
                        documents,
                        citations,
                        extractor=extract_annotations_from_docs,
                        turn_generation=stream_generation,
                    )
                elif ev.type == "citations_add":
                    incr_citations, incr_attempt = _merge_citations_add_payload(
                        incr_citations, ev.payload, valid_ids, incr_attempt
                    )
                    citations = incr_citations
                    note_stream_references(
                        sid,
                        resolved_id,
                        documents,
                        citations,
                        extractor=extract_annotations_from_docs,
                        turn_generation=stream_generation,
                    )
                # "message"는 위 content 분기에서 이미 처리됨 (payload 미사용)
            _emit(False)
    except Exception as exc:
        logger.exception("[CHAT] 스트리밍 소비 오류: %s", exc)
        # A stale (pre-reset) worker must not clear the new turn's flags
        # (round-5/12 pins): release this turn's hold and clear only when
        # no other turn remains in flight.
        _finish_generation_turn()
        if _generation_unchanged(sid, stream_generation):
            SessionManager.add_message(
                "assistant",
                accumulated.strip(),
                msg_type="general",
                msg_id=resolved_id,
                thought=thought,
                documents=documents,
                metrics=metrics,
                citations=citations,
                process_steps=process_steps[-10:],
                error=friendly_error_message(exc),
                session_id=sid,
            )
        _emit(False)
        result = _target_message_dict(sid, resolved_id)
        if result is not None and not result.get("content") and accumulated.strip():
            # D3: get() 반환은 저장소 복사본이므로 직접 대입은 영속화되지
            # 않는다. 동일 msg_id add_message가 제자리 갱신하므로 그 경로로
            # 확정한다 (구 별칭 write-back 대체).
            SessionManager.add_message(
                "assistant",
                accumulated.strip(),
                msg_type="general",
                msg_id=resolved_id,
                thought=thought,
                documents=documents,
                metrics=metrics,
                citations=citations,
                process_steps=process_steps[-10:],
                error=friendly_error_message(exc),
                session_id=sid,
            )
            result = _target_message_dict(sid, resolved_id)
        # Same PDF side-effect finalization as the success path: the
        # error branch discards the turn's prewarm plan and clears any
        # annotations hydrated before the failure was persisted.
        _finalize_pdf_side_effects(sid, resolved_id)
        return result

    cancelled = bool(SessionManager.get("generation_cancel", False, session_id=sid))
    _t_persist = time.perf_counter()

    cached_processed = (
        format_chat_display_text(accumulated, is_assistant=True)
        if accumulated
        else None
    )

    # A reset landing mid-consume advances the generation: the stale
    # worker must not resurrect its turn afterwards (round-3 pin).
    if _generation_unchanged(sid, stream_generation):
        SessionManager.add_message(
            "assistant",
            accumulated,
            msg_type="general",
            msg_id=resolved_id,
            thought=thought,
            documents=documents,
            metrics=metrics,
            citations=citations,
            process_steps=process_steps[-10:],
            processed_content=cached_processed,
            cancelled=cancelled,
            session_id=sid,
        )
    logger.info(
        "[PERF] consume persist took %.3fs (%d docs, %d citations)",
        time.perf_counter() - _t_persist,
        len(documents),
        len(citations),
    )
    # 확정 상태 저장이 클리어보다 먼저 수행되어야 한다 (G4 순서 함정 회귀 방지).
    _finish_generation_turn()
    # 스트림 종료 스냅샷을 1회 더 전달 (최종 누적 메타데이터를 라이브 렌더에 반영).
    _emit(cancelled)
    # 완료 턴의 PDF 주석 반영 (기존 백그라운드 스레드 finally 역할을 동기 수행).
    _finalize_pdf_side_effects(sid, resolved_id)
    return _target_message_dict(sid, resolved_id)
