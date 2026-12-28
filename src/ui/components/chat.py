"""
채팅 인터페이스 컴포넌트 - 통합 타임라인 버전.

모든 이벤트(문서 업로드, 분석 진행, 대화 메시지, 생각 과정)를
단일 연대기순 타임라인으로 렌더링합니다.

구조 (P3 모듈 분리):
- ``chat_references``: 참조 (페이지/doc 점프) 렌더.
- ``chat_build``: 문서 분석 (빌드) 진행 렌더.
- 본 모듈: 메시지/타임라인/스트리밍 렌더 및 위 모듈 재-export.
"""

import html
import logging
import sys
import time
import uuid
from typing import Any

import streamlit as st
from streamlit.runtime.scriptrunner_utils.exceptions import StopException

from common.utils import (
    normalize_latex_delimiters,
    strip_context_tokens,  # noqa: F401 — legacy test patch seam
)
from core.build_state import BuildPhase
from core.session import SessionManager
from ui.components.chat_autoscroll import render_autoscroll_sentinel
from ui.components.common import (
    AVATARS,
    as_dict,
    as_list,
    as_text,
    format_chat_display_text,
    resolve_pdf_annotations,
    retry_actions,
    role_avatar,
    status_line,
    ui_error,
)
from ui.components.message_export import answer_to_json, answer_to_markdown
from ui.components.streaming import (
    _AUX_STATE_KEY,
    _clear_aux_state,
    _content_generator,
    _finalize_pdf_side_effects,
    _generation_unchanged,
    _safe_session_generation,
)
from ui.strings import PHASE_KEYWORDS, get_phase_labels, get_short_phase_labels, t
from ui.widget_keys import MAIN_CHAT_INPUT_KEY, message_widget_key

logger = logging.getLogger(__name__)


def _safe_export_stem(msg_id: Any) -> str:
    """Filesystem-safe stem for export filenames; falls back to ``answer``."""
    raw = str(msg_id) if msg_id is not None else ""
    cleaned = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in raw)
    cleaned = cleaned.strip("_")
    return cleaned[:48] or "answer"


def _render_export_actions(
    msg_id: Any,
    content: str,
    thought: str | None,
    documents: list[Any] | None,
    citations: list[dict[str, Any]] | None,
    metrics: dict | None,
) -> None:
    """Compact export row for a completed answer: Markdown + JSON download.

    Reference order mirrors the on-screen list (``ordered_reference_entries``).
    A horizontal container holds the two content-width (the ``download_button``
    default) buttons side by side; the container is not unpacked so the helper
    stays safe under a mocked ``st`` in unit tests.
    """
    entries = ordered_reference_entries(documents, citations)
    stem = _safe_export_stem(msg_id)
    with st.container(horizontal=True):
        st.download_button(
            t("export_markdown"),
            data=answer_to_markdown(content, entries).encode("utf-8"),
            file_name=f"{stem}.md",
            mime="text/markdown",
            key=message_widget_key("export_md", msg_id),
            help=t("export_help"),
        )
        st.download_button(
            t("export_json"),
            data=answer_to_json(content, thought, entries, metrics).encode("utf-8"),
            file_name=f"{stem}.json",
            mime="application/json",
            key=message_widget_key("export_json", msg_id),
            help=t("export_help"),
        )


def _render_regenerate_action(msg_id: Any, query: Any, session_id: Any) -> None:
    """Completed-answer regenerate button: re-run the question as a new turn.

    Hidden when the query is unknown (legacy messages) or a generation is
    already in flight. Reuses ``_retry_stopped_answer`` (re-submits the query
    through ``_start_streaming_turn``); the button label carries the intent.
    """
    q = str(query).strip() if isinstance(query, str) else ""
    if not q:
        return
    sid = session_id or SessionManager.get_session_id()
    if SessionManager.get("is_generating_answer", False, sid):
        return
    st.button(
        t("action_regenerate"),
        key=message_widget_key("regen", msg_id, scope=str(sid)),
        on_click=_retry_stopped_answer,
        args=(sid, q),
        help=t("action_regenerate_help"),
        width="content",
    )


def render_message(
    role: str,
    content: str,
    thought: str | None = None,
    documents: list[Any] | None = None,
    metrics: dict | None = None,
    processed_content: str | None = None,
    msg_type: str = "general",
    wrap_in_container: bool = True,
    msg_index: int = 0,
    is_latest: bool = False,
    citations: list[dict[str, Any]] | None = None,
    process_steps: list[str] | None = None,
    **kwargs,
) -> None:
    """메시지를 렌더링하는 통합 엔진.

    신뢰 경계: `processed_content`는 호출자가 이미 HTML 이스케이프한 안전한
    마크다운/HTML만 전달해야 한다. 이 인자는
    unsafe_allow_html=True로 렌더되므로 원시 LLM 출력을 그대로 넘기지 않는다.
    원시 텍스트는 `content`로 전달하면 본문 경로에서 자동 이스케이프된다.
    """
    # role→avatar 매핑은 common.role_avatar에만 둔다 (인라인 분기 drift 방지).
    avatar_icon = role_avatar(role)
    msg_id = kwargs.get("msg_id", f"msg_{msg_index}")
    citations = citations or kwargs.get("citations")
    cancelled = bool(kwargs.get("cancelled", False))
    process_steps = process_steps or kwargs.get("process_steps") or []
    # Boundary normalization (shared single source): scalar payloads from
    # corrupt persisted messages degrade to empty instead of crashing.
    documents = as_list(documents)
    citations = as_list(citations)
    process_steps = as_list(process_steps)

    with (
        st.chat_message(role, avatar=avatar_icon)
        if wrap_in_container
        else st.container()
    ):
        # 오류 메시지: 증거(익스팬더)를 보존하면서 부분 답변 본문과 오류를 안내한다.
        # 기존 early return은 thought/documents/citations 접근을 통째로 버렸다.
        # 익스팬더는 이 분기 안에서만 렌더한다 (아래 일반 분기와 중복 금지 —
        # 동일 msg_id 키의 익스팬더가 2개면 StreamlitDuplicateElementKey).
        error = kwargs.get("error")
        if error:
            # Legacy error turns persisted the friendly error as the body;
            # painting it again above the error line would duplicate it.
            body_is_error = bool(content) and str(content) == str(error)
            has_content = bool(processed_content or content) and not body_is_error
            if has_content:
                if processed_content:
                    st.markdown(processed_content, unsafe_allow_html=True)
                else:
                    display_text = format_chat_display_text(
                        content, is_assistant=(role == "assistant")
                    )
                    st.markdown(display_text, unsafe_allow_html=(role == "assistant"))
            ui_error(f"{t('error_prefix')}{error}")
            # UX-4: 오류 턴 데드엔드 해소 — 재시도 가능 오류면 직전 질문 재전송
            # 버튼을 렌더한다 (중단 턴의 retry_stopped 패턴과 동일 콜백 재사용).
            if role == "assistant":
                _render_error_retry(msg_id, error, session_id=kwargs.get("session_id"))
            # 오류 안내 다음에 참조를 배치한다 (정상 턴과 동일한 위계).
            if role == "assistant" and (documents or citations):
                render_reference_list(msg_id, documents, citations)
            return

        # 인용 익스팬더 삭제: 완료 메시지는 상태 1줄 + 본문 + 점프 스트립만 렌더한다.
        # (thought/documents/citations 익스팬더, 툴팁 주입 모두 제거 — 하이라이트
        # 데이터(documents/citations 영속)는 유지하고 UI 계산만 끊는다.)

        # 답변 위 상태 1줄 (완료 후에도 유지): 스트리밍 때와 같은 위치.
        if role == "assistant" and not cancelled:
            final_line = _final_status_line(process_steps, citations, metrics)
            if final_line:
                st.caption(final_line)

        # 본문 내용
        if processed_content:
            st.markdown(processed_content, unsafe_allow_html=True)
        else:
            display_text = format_chat_display_text(
                content, is_assistant=(role == "assistant")
            )
            st.markdown(display_text, unsafe_allow_html=(role == "assistant"))

        # 중단 사실은 본문 바로 뒤에 알린다 (점프 버튼 목록 아래로 밀지 않는다).
        # 빈 본문 턴에 부분 답변이 보존됐다고 말하지 말고, 오류 턴과 같은
        # 재시도 버튼으로 데드엔드를 풀어준다.
        if role == "assistant" and cancelled and msg_type == "general":
            if content or processed_content:
                st.caption(t("caption_stopped_partial"))
            else:
                st.caption(t("status_stopped"))
            _render_error_retry(msg_id, None, session_id=kwargs.get("session_id"))

        # 문서별 한 줄 요약 참조 목록 (기존 [1][2] 배지 + 지표 캡션 대체).
        if role == "assistant" and (documents or citations):
            render_reference_list(msg_id, documents, citations)

        # 완료된 답변 내보내기(Markdown/JSON 다운로드)와 재생성. 오류 턴은 위
        # 에서 이미 반환했고, 중단된 부분 답변은 내보내지 않고 재생성하지 않는다.
        if role == "assistant" and not cancelled:
            _render_export_actions(
                msg_id, content, thought, documents, citations, metrics
            )
            _render_regenerate_action(
                msg_id, kwargs.get("query"), kwargs.get("session_id")
            )


def _render_build_error_message(msg: dict[str, Any]) -> None:
    """타임라인 내 build_error 메시지를 오류 말풍선으로 렌더링합니다."""
    role = msg.get("role", "system")
    chat_role = "assistant" if role == "assistant" else "system"
    error_text = msg.get("error") or msg.get("content") or "Unknown error"
    with st.chat_message(chat_role, avatar=AVATARS["error"]):
        ui_error(str(error_text))


def _prune_stream_html_caches(messages: list[dict[str, Any]]) -> None:
    """Drop _stream_html_* caches whose message no longer exists."""
    live_ids = {
        str(m.get("msg_id", ""))
        for m in messages
        if isinstance(m, dict) and m.get("msg_id")
    }
    for key in list(st.session_state.keys()):
        key_str = str(key)
        if key_str.startswith("_stream_html_") and (
            key_str[len("_stream_html_") :] not in live_ids
        ):
            del st.session_state[key]


def _render_unified_timeline(current_sid: str) -> None:
    _t_tl = time.perf_counter()
    messages = SessionManager.get_messages(session_id=current_sid) or []
    _prune_stream_html_caches(messages)
    n_msgs = len(messages)

    # [FAST-PATH] 콜드 스타트 시 messages가 비어있으면 불필요한 루프 없이 온보딩 즉시 렌더링
    if not messages:
        _render_guidance_panel()
        return

    # 순수 대화 턴(사용자 질문 또는 어시스턴트 응답)만 엄격하게 필터링.
    # 시스템 제어 토큰(READY_FOR_QUERY), 로그(log), 빌드 진행/에러(build_progress/build_error)는 제외하여
    # 실제 대화가 없으면 반드시 온보딩 가이드 패널이 노출되도록 보장한다.
    chat_messages = [
        m
        for m in messages
        if m.get("role") in ("user", "assistant")
        and m.get("msg_type") in ("general", "streaming")
        and str(m.get("content", "")).strip() != "READY_FOR_QUERY"
    ]

    # 시스템/로그 메시지만 있고 실제 대화가 아직 시작되지 않은 경우
    if not chat_messages:
        # 온보딩은 _render_guidance_panel 단일 소스에 위임한다 (파일 게이트는
        # 패널 내부에 일원화 — 여기서 중복 검사하지 않는다).
        _render_guidance_panel()
        # 대화 시작 전에 발생한 업로드·모델교체·빌드 오류(build_error)는 누락하지 않고 표시한다.
        for msg in messages:
            if msg.get("msg_type") == "build_error":
                _render_build_error_message(msg)
        # 문서 분석 완료 시 상단 status 블록("준비 완료")과 하단 입력창 placeholder가
        # 상태 안내 및 질문 유도를 전담하므로, 증발하는 중복 더미 말풍선은 렌더링하지 않고 종료
        return

    # 대화가 시작된 이후에는 messages 목록에 있는 내용들이 순서대로 출력됨
    # is_latest는 가시 마지막 메시지 기준: 스킵되는 내부 메시지(build_progress,
    # READY_FOR_QUERY)가 말미에 있어도 실제 마지막 답변의 익스팬더가 펼쳐진다.
    last_visible = len(messages) - 1
    while last_visible >= 0:
        _m = messages[last_visible]
        if not (
            (_m.get("role") == "system" and _m.get("msg_type") == "build_progress")
            or _m.get("content") == "READY_FOR_QUERY"
        ):
            break
        last_visible -= 1
    for i, msg in enumerate(messages):
        role = msg.get("role", "user")
        content = msg.get("content", "")
        mtype = msg.get("msg_type", "general")
        is_latest = i == last_visible

        # 시스템/로그 메시지 처리
        if role == "system":
            if mtype == "build_progress":
                continue

            elif mtype == "build_error":
                _render_build_error_message(msg)
                continue

            elif mtype == "log":
                st.caption(content)
                continue

            # [개선] _render_doc_context_inline 호출 제거, 일반 시스템 알림만 단일 렌더
            with st.chat_message("system"):
                st.markdown(content)
            continue

        # READY_FOR_QUERY 같은 내부 메시지는 스킵
        if content == "READY_FOR_QUERY":
            continue

        # 어시스턴트 역할로 기록된 업로드/모델교체/빌드 오류도 오류 말풍선으로 통일 렌더링
        if mtype == "build_error":
            _render_build_error_message(msg)
            continue

        # 스트리밍 중인 메시지: 단일 pass로 직접 렌더.
        # 슬롯(st.empty)을 쓰지 않고 매 렌더 msg 딕셔너리를 통째로 다시 그리므로
        # 익스팬더가 항상 본문 위에 고정된다.
        if mtype == "streaming":
            # 활성 스트리밍 턴(입력창 아래 아닌 대화 안에 렌더)은 이 타임라인
            # 브랜치에서 라이브 렌더와 스트림 소비를 함께 수행한다.
            is_active = bool(
                SessionManager.get("is_generating_answer", False, current_sid)
                and SessionManager.get("active_stream_msg_id", "", current_sid)
                == msg.get("msg_id")
            )
            if is_active:
                # [DEFENSE-IN-DEPTH] 핵심 타임아웃 회수(watchdog)와 병행하는
                # best-effort 보강: 스트림 소비 경로가 L922/938 리셋에 도달하기
                # 전에 비정상 종료(setup 예외 등)하면 플래그가 True로 고착된다.
                # 정상/오류 경로는 이미 False로 리셋하므로 가드로 no-op 처리되고,
                # 비정상 탈출 시에만 강제 리셋해 입력창 고착을 막는다.
                turn_settled = [False]
                try:
                    _render_streaming_with_write_stream(
                        msg,
                        current_sid,
                        query=msg.get("query", ""),
                        turn_settled=turn_settled,
                    )
                finally:
                    if not turn_settled[0] and SessionManager.get(
                        "is_generating_answer", False, current_sid
                    ):
                        SessionManager.finish_generation_turn(current_sid)
                continue
            with st.chat_message("assistant", avatar=AVATARS["assistant"]):
                _draw_streaming_message(msg, current_sid)
            continue

        # 일반 완료된 메시지 (사용자/어시스턴트)
        render_message(
            role=role,
            content=content,
            thought=msg.get("thought"),
            documents=msg.get("documents"),
            metrics=msg.get("metrics"),
            processed_content=msg.get("processed_content"),
            msg_type=mtype,
            msg_index=i,
            msg_id=msg.get("msg_id"),
            is_latest=is_latest,
            error=msg.get("error"),
            cancelled=msg.get("cancelled", False),
            citations=msg.get("citations"),
            process_steps=msg.get("process_steps"),
            query=msg.get("query"),
            session_id=current_sid,
        )

    logger.info(
        "[PERF] _render_unified_timeline: rendered %d msg(s) in %.3fs",
        n_msgs,
        time.perf_counter() - _t_tl,
    )


# ---------------------------------------------------------------------------
# 스트리밍 전용 렌더 (단일 pass, 폴링 없음)
# ---------------------------------------------------------------------------

# 프로세스 위상 라벨 (Phase 3: 답변 위 자막용). status 텍스트 키워드 기반으로
# 진행 위상을 추론해 "문서 검색 → 증거 수집 → 답변 생성" 흐름을 표시한다.
# NOTE: 라벨은 호출 시점의 활성 로케일로 해석해야 스트리밍 중 언어 전환이
# 자막에 실시간 반영된다. import 시점에 바인딩하면 이전 언어로 고정되므로
# 아래 함수들은 모듈 상수가 아닌 get_phase_labels()를 직접 호출한다.
# [최적화] 위상 판정용 정적 소문자 키워드 튜플 (언어팩 t() 호출 오버헤드 0화)
_STATIC_PHASE_KEYWORDS: tuple[tuple[str, ...], ...] = tuple(
    tuple(k.lower() for k in keywords) for _, keywords in PHASE_KEYWORDS
)
_EVIDENCE_PHASE_IDX: int = next(
    i for i, (key, _) in enumerate(PHASE_KEYWORDS) if key == "phase_evidence_collection"
)
_SEARCH_PHASE_IDX: int = next(
    i for i, (key, _) in enumerate(PHASE_KEYWORDS) if key == "phase_document_search"
)


def _infer_proc_phase(status_text: str) -> int:
    """status 텍스트가 속한 프로세스 위상 인덱스를 반환한다 (미검출 -1)."""
    if not status_text:
        return -1
    lowered = status_text.lower()
    # [최적화] UI 번역 문자열(t())을 호출하는 get_phase_labels() 대신 정적 키워드 튜플 직접 조회
    for idx, keywords in enumerate(_STATIC_PHASE_KEYWORDS):
        if any(k in lowered for k in keywords):
            return idx
    return -1


def _proc_phase_caption(
    status_text: str, elapsed_sec: float, extra: str | None = None
) -> str:
    """답변 위 자막용 프로세스 위상 캡션 텍스트를 만든다."""
    active_idx = _infer_proc_phase(status_text)
    if active_idx >= 0:
        phrase = f"▸ {get_phase_labels()[active_idx][0]}"
    elif status_text:
        phrase = f"▸ {t('status_short_active')}"
    else:
        # 빈 상태는 첫 본문/마무리 구간에서만 발생하므로 생성 위상으로 유지한다.
        phrase = f"▸ {t('phase_answer_generation')}"
    return status_line(phrase, extra or "", f"{elapsed_sec:.0f}s ▍")


def _live_status_line(status_text: str, elapsed_sec: float, n_citations: int) -> str:
    """스트리밍 중 답변 위 1줄 자막: 위상 + 인용 개수 + 경과 (2줄 금지)."""
    extra = None
    if n_citations > 0:
        extra = t("status_citation_count").format(n=n_citations)
    return _proc_phase_caption(status_text, elapsed_sec, extra=extra)


def _final_status_line(
    process_steps: list[str] | None,
    citations: list[dict[str, Any]] | None,
    metrics: dict | None,
) -> str:
    """완료 후 답변 위에 유지되는 1줄 자막: 전 단계 ✓ + 인용 개수 + 총 시간.

    스트리밍 tail과 완료 메시지 렌더가 공유한다. 판단 근거가 전혀 없으면
    빈 문자열을 반환하고 호출자는 캡션을 그리지 않는다 (팬텀 캡션 금지).
    """
    steps = [s for s in as_list(process_steps) if isinstance(s, str) and s.strip()]
    # Count referenceable citations only: gapped citations_add merges keep {}
    # placeholder holes (round-12/13 pin), and those must not inflate the count
    # beyond the reference rows that actually render (is_referenceable is the
    # renderer's single-source criterion).
    n_cit = sum(1 for c in as_list(citations) if is_referenceable(c))
    # Boundary normalization: a corrupt persisted metrics (str/list/int) degrades
    # to empty instead of crashing .get (same contract as as_list above).
    total = as_dict(metrics).get("total_time", 0)
    has_time = isinstance(total, (int, float)) and total > 0
    if not steps and n_cit == 0 and not has_time:
        return ""
    done: set[int] = set()
    for s in steps:
        idx = _infer_proc_phase(s)
        if idx >= 0:
            done.add(idx)
    # The stream emits no status event for evidence collection. Citations are
    # the UI signal that the evidence phase finished.
    if n_cit > 0:
        done.add(_EVIDENCE_PHASE_IDX)
    # Phases run sequentially: evidence done implies search finished. The
    # query-cache shortcut skips the retrieval node (no search status step),
    # but its citations still prove both phases completed.
    if _EVIDENCE_PHASE_IDX in done:
        done.add(_SEARCH_PHASE_IDX)
    parts: list[str] = []
    for idx, label in enumerate(get_short_phase_labels()):
        parts.append(f"✓ {label}" if idx in done else label)
    line = status_line(*parts)
    if n_cit > 0:
        line = status_line(line, t("status_citation_count").format(n=n_cit))
    if has_time:
        line = status_line(line, f"{total:.1f}s")
    return line


def get_stopped_answer_actions() -> dict[str, Any]:
    """중단된 답변용 구조화 액션 (chat_build.get_build_error_actions 미러링)."""
    message = t("status_stopped")
    return retry_actions(message, t("action_retry_answer"), "answer")


def _last_user_query(session_id: str | None = None) -> str:
    """타임라인에서 가장 최근 사용자 질문을 반환한다 (없으면 "").

    Direct SessionManager call — no AttributeError fallback: the real
    surface always has ``get_messages`` and a try/except probe here would
    silently tolerate incomplete test doubles (capability-probe class;
    gate: tests/unit/test_session_manager_surface_gate.py).
    """
    messages = SessionManager.get_messages(session_id=session_id) or []
    for msg in reversed(messages):
        if not isinstance(msg, dict):
            continue
        if msg.get("role") == "user" and str(msg.get("content") or "").strip():
            return str(msg.get("content")).strip()
    return ""


def _query_for_error_turn(msg_id: str, session_id: str | None = None) -> str:
    """Return the question stored on the error turn itself, if any."""
    messages = SessionManager.get_messages(session_id=session_id) or []
    for msg in reversed(messages):
        if not isinstance(msg, dict):
            continue
        if str(msg.get("msg_id", "")) == msg_id:
            return str(msg.get("query") or "").strip()
    return ""


def _render_error_retry(
    msg_id: str, error: object, session_id: str | None = None
) -> None:
    """UX-4: 오류 턴에 직전 질문 재전송 버튼을 렌더한다 (재시도 불가면 생략)."""
    if isinstance(error, dict) and error.get("retryable") is False:
        return
    sid = session_id or SessionManager.get_session_id()
    query = _query_for_error_turn(msg_id, session_id=sid) or _last_user_query(
        session_id=sid
    )
    if not query:
        return
    if SessionManager.get("is_generating_answer", False, sid):
        return
    st.button(
        t("action_retry_answer"),
        key=message_widget_key("retry_error", msg_id, scope=str(sid)),
        on_click=_retry_stopped_answer,
        args=(sid, query),
        help=t("action_retry_answer_help"),
        width="stretch",
    )


def _retry_stopped_answer(sid: str, query: str) -> None:
    """중단된 턴의 마지막 질문을 새 스트리밍 플레이스홀더로 재제출하는 콜백."""
    if not query.strip():
        return
    _start_streaming_turn(sid, query)


def _draw_streaming_message(msg: dict[str, Any], current_sid: str) -> None:
    """스트리밍 메시지를 그립니다 (단일 pass 렌더).

    라이브 스트리밍은 ``_render_streaming_with_write_stream``이 ``st.write_stream``
    기반으로 동일 script run 안에서 처리한다. 이 함수는 그 비활성/폴백 브랜치로,
    렌더 시점의 msg 스냅샷을 한 번 읽어 익스팬더("Answer details")를 먼저 그리고
    그 아래에 본문을 그린다. 내용이 없는(■ 중지로 영속을 건너뛴) 플레이스홀더는
    [UX-3] 조기 분기에서 중립 캡션("생성이 중단되었습니다")으로 처리한다.
    """
    # Boundary normalization: a corrupt snapshot's content/thought degrades to
    # empty instead of crashing .replace/.strip downstream (as_list contract).
    if not isinstance(msg.get("content", ""), str):
        msg = {**msg, "content": as_text(msg.get("content"))}
    if msg.get("thought") is not None and not isinstance(msg.get("thought"), str):
        msg = {**msg, "thought": as_text(msg.get("thought"))}

    # 스트리밍 중 오류가 실린 메시지는 즉시 표면화
    if msg.get("error"):
        ui_error(str(msg.get("error")))
        return

    # [UX-3] 내용이 없는(■ 중지로 영속을 건너뛴) 스트리밍 플레이스홀더:
    # "Generating..." 거짓 진행 표시 금지. 중립 문구로 처리하고 진행 expander 생략.
    if not msg.get("content"):
        actions = get_stopped_answer_actions()
        st.caption(t("status_stopped"))
        query = msg.get("query", "") or ""
        st.button(
            actions["cta"][0],
            key=message_widget_key(
                "retry_stopped", msg.get("msg_id", ""), scope=current_sid
            ),
            on_click=_retry_stopped_answer,
            args=(current_sid, query),
            disabled=not query.strip(),
            help=t("action_retry_answer_help"),
            width="stretch",
        )
        return

    status_text = msg.get("status", t("status_fallback_generating"))
    cancel_requested = bool(SessionManager.get("generation_cancel", False, current_sid))
    if cancel_requested:
        status_text = t("status_fallback_stopping")

    # 실시간 상태 표시 — 영속 익스팬더(본문 위에 고정, 생성 완료 후에도 유지).
    render_generation_expander(
        msg, expanded=False, generating=True, status_text=status_text
    )

    # 비활성 플레이스홀더의 부분 본문 — 라이브 커서는 활성 스트림 전용이므로
    # 여기서는 붙이지 않는다(영구 깜빡임 방지).
    raw_content = msg.get("content", "")
    msg_id = msg.get("msg_id", "")
    cache_key = f"_stream_html_{msg_id}"
    if raw_content:
        cached = st.session_state.get(cache_key)
        if not cached or cached["raw"] != raw_content:
            processed = normalize_latex_delimiters(html.escape(raw_content))
            st.session_state[cache_key] = {
                "raw": raw_content,
                "html": processed,
            }
        else:
            processed = cached["html"]
        st.markdown(processed, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# 메인 렌더링
# ---------------------------------------------------------------------------


def _record_turn_start(sid: str, msg_id: str, t_start: float) -> None:
    """Persist the turn start clock for post-stream [PERF] elapsed baselines."""
    SessionManager.set("perf_turn_start", t_start, session_id=sid)
    SessionManager.set("perf_turn_msg_id", msg_id, session_id=sid)


def _start_streaming_turn(
    sid: str, query: str, *, turn_start: float | None = None
) -> str:
    """Create the empty streaming placeholder and arm the generation flags.

    ``generation_cancel`` is always cleared: a Stop click queued during the
    previous run must not cancel this turn. The perf clock is optional so the
    retry path keeps its original no-clock behavior.
    """
    stream_msg_id = str(uuid.uuid4())
    SessionManager.add_message(
        "assistant",
        "",
        msg_type="streaming",
        msg_id=stream_msg_id,
        query=query,
        thought="",
        documents=[],
        metrics={},
        citations=[],
        processed_content=None,
        session_id=sid,
    )
    SessionManager.begin_generation_turn(sid, clear_cancel=True)
    SessionManager.set("active_stream_msg_id", stream_msg_id, sid)
    if turn_start is not None:
        _record_turn_start(sid, stream_msg_id, turn_start)
    return stream_msg_id


def report_rerun_wall_if_pending(sid: str) -> None:
    """Log the true post-stream rerun wall on the script run after st.rerun().

    The streaming tail persists ``perf_rerun_start`` before raising through
    ``st.rerun()`` (which discards locals via RerunException), so the next
    script run landing here measures the real wall (queue + boot + first
    render) instead of the ~0ms ``st.rerun()`` call time. Logging only —
    pending keys are consumed exactly once.
    """
    start = SessionManager.get("perf_rerun_start", None, sid)
    if start is None:
        return
    try:
        wall_sec = time.perf_counter() - float(start)
    except (TypeError, ValueError):
        wall_sec = -1.0
    msg_id = SessionManager.get("perf_rerun_msg_id", "", sid) or ""
    SessionManager.set("perf_rerun_start", None, session_id=sid)
    SessionManager.set("perf_rerun_msg_id", None, session_id=sid)
    if wall_sec < 0:
        return
    turn_start = SessionManager.get("perf_turn_start", None, sid)
    try:
        turn_sec = (
            time.perf_counter() - float(turn_start) if turn_start is not None else -1.0
        )
    except (TypeError, ValueError):
        turn_sec = -1.0
    if turn_sec >= 0:
        logger.info(
            "[PERF] rerun-wall msg_id=%s took %.3fs turn_elapsed=%.3fs",
            msg_id,
            wall_sec,
            turn_sec,
        )
    else:
        logger.info("[PERF] rerun-wall msg_id=%s took %.3fs", msg_id, wall_sec)


def render_chat_messages_area() -> None:
    """Renders the chat column: unified timeline (streaming included)."""
    current_sid = SessionManager.get_session_id()
    report_rerun_wall_if_pending(current_sid)

    # 분석 상태 블록은 타임라인 흐름 안에 둔다(별도 배치 시 시작 말풍선과
    # 레이아웃 충돌). 마운트 판단은 BuildState 단일 predicate에 위임한다
    # (should_mount_fragment: 비터미널일 때만 fragment, 그 외 정적 block).
    # 평탄키(is_building_rag/rebuild_cancelled) 직접 분기는 폐지(3B) —
    # 입력 placeholder 가드(_resolve_chat_input_state)용으로만 유지한다.
    # 유휴 폴링 금지, run_every 없음(4A). 진행 중 갱신은 빌드 워커의
    # 상태 전파 rerun으로 전달된다.
    has_uploaded_file = bool(
        SessionManager.get("last_uploaded_file_name", "", current_sid)
        or SessionManager.get("file_hash", "", current_sid)
    )

    # [최적화] 문서가 전혀 없는 초기 상태에서는 빌드 상태 블록/프래그먼트를 평가하지 않고 건너뜀
    if has_uploaded_file:
        from ui.components.doc_analysis.panel import should_mount_fragment

        if should_mount_fragment(current_sid):
            _render_build_progress_fragment(current_sid)
        else:
            _render_build_progress_block(current_sid)

    # 통합 타임라인 렌더. 스트리밍 메시지도 단일 pass로 직접 렌더하므로
    # 익스팬더 위치가 안정적으로 유지된다.
    _render_unified_timeline(current_sid)

    is_active = bool(
        SessionManager.get("is_generating_answer", False, current_sid)
        and SessionManager.get("active_stream_msg_id", "", current_sid)
    )
    render_autoscroll_sentinel(current_sid, force=is_active)


def _resolve_chat_input_state(sid: str) -> tuple[str, bool]:
    """사용자의 현재 컨텍스트에 부합하는 플레이스홀더와 활성화 여부를 결정합니다."""
    is_generating = bool(SessionManager.get("is_generating_answer", False, sid))
    is_swapping = bool(SessionManager.get("is_swapping_model", False, sid))
    is_building = bool(SessionManager.get("is_building_rag", False, sid))
    has_file = bool(SessionManager.get("last_uploaded_file_name", "", sid))
    is_ready = SessionManager.is_ready_for_chat(session_id=sid)
    messages = SessionManager.get_messages(session_id=sid) or []

    # 1. 답변 생성 중
    if is_generating:
        return t("chat_placeholder_generating"), False

    # 2. 모델 교체 중
    if is_swapping:
        return t("chat_placeholder_swapping"), True

    # 3. 문서 분석/인덱싱 진행 중 (기존의 치명적 오류 해결)
    if is_building:
        return t("chat_placeholder_building"), True

    # 4. 문서가 아직 업로드되지 않음
    if not has_file:
        return t("chat_placeholder_no_pdf"), True

    # 4b. 터미널 빌드 실패/취소: 사용자 행동(retry/재업로드)이 필요하므로
    # "기다려 주세요"로 오도하지 않고 진실하게 안내한다.
    build = SessionManager.get_build_state(session_id=sid)
    if build is not None and build.phase in (BuildPhase.ERROR, BuildPhase.CANCELLED):
        return t("chat_placeholder_build_failed"), True

    # 5. 문서는 올라왔으나 파이프라인 준비 미완료 (오류 등)
    if not is_ready:
        return t("chat_placeholder_not_ready"), True

    # 6. 준비 완료: 첫 질문 vs 후속 질문 분기
    has_user_msg = any(m.get("role") == "user" for m in messages)
    if not has_user_msg:
        return t("chat_placeholder_ready"), False

    return t("chat_placeholder_next"), False


def render_chat_input_area() -> None:
    """Renders the native st.chat_input() at the bottom of the chat column.

    입력창 영역에는 폴링 fragment를 쓰지 않는다. 제출(submit_mode="stop")과
    스트리밍 소비는 **동일한 script run** 안에서 처리한다: 제출 시 st.rerun()을
    호출하지 않으면(분할 시 ■ 중지 버튼 미렌더 — Playwright 실측), ui.py가
    메시지 영역보다 먼저 렌더해 둔 입력창 뒤에서 타임라인의 `mtype=="streaming"`
    브랜치가 run 후반부에 st.write_stream으로 스트림을 소비한다. 생성 완료/예외/
    중지는 _render_streaming_with_write_stream의 finally가 is_generating_answer를
    즉시 False로 리셋한다(INT-입력동결 방지). 빌드 진행 바는 이 영역이 아닌 별도의
    ``_render_build_progress_fragment``(빌드 중에만 마운트, run_every 없음)가 담당한다.
    """
    current_sid = SessionManager.get_session_id()

    # 생성 중에도 위젯을 disabled로 계속 렌더(입력창 소실 방지).
    # 재시도(_retry_stopped_answer)처럼 입력창·사이드바가
    # is_generating_answer=True 상태에서 먼저 그려진 경우에는 스트리밍 종료 후
    # st.rerun()을 생략하면 사이드바 잠금 및 입력창 안내 문구가 고착되므로 기록한다.
    SessionManager.set(
        "_ui_rendered_while_generating",
        bool(SessionManager.get("is_generating_answer", False, current_sid)),
        session_id=current_sid,
    )
    input_placeholder, input_disabled = _resolve_chat_input_state(current_sid)

    # [UX-3] 실사용 취소 = 네이티브 ■ 중지(submit_mode="stop") — ScriptRunner가
    # StopException(BaseException)을 발생시켜 영속화(아래 :628-645)를 건너뛴다.
    # generation_cancel 플래그는 프로그래매틱 전용(현재 src 호출자 없음)이며
    # 영속 메시지의 cancelled 마커로만 쓰인다.
    user_query = st.chat_input(
        input_placeholder,
        disabled=input_disabled,
        key=MAIN_CHAT_INPUT_KEY,
        submit_mode="stop",
    )

    if user_query:
        if input_disabled:
            ui_error(input_placeholder)
            return
        # submit_mode="stop" keeps the textarea enabled during generation so the
        # native stop button remains available, but a typed submission while a
        # stream is active would overwrite the active stream state and lose the
        # in-progress answer. Ignore it and let the current stream finish/stop.
        if SessionManager.get("is_generating_answer", False, current_sid):
            logger.info(
                "[CHAT] Ignored chat submission while generating (sid=%s)", current_sid
            )
            ui_error(t("chat_placeholder_generating"))
            return
        query_text = user_query.strip()
        if query_text:
            _t_submit = time.perf_counter()
            SessionManager.add_message("user", query_text, session_id=current_sid)

            # [FIX-ORDER] 스트리밍 버블을 입력창 아래(분리)가 아닌 대화 타임라인
            # 안(질문 바로 아래)에 그리려면, 스트리밍 루프를 입력 영역에서 직접
            # 돌리지 않는다. 대신 `streaming` 타입 플레이스홀더와 플래그를 세운 뒤
            # **이 동일한 script run의 후반부**(ui.py가 입력 영역을 메시지 영역보다
            # 먼저 렌더하므로 [FIX-STREAM-INPUT]) 타임라인의 `mtype=="streaming"`
            # 브랜치가 라이브 렌더 + 스트림 소비를 함께 수행한다.
            # ⚠️ 여기서 st.rerun()을 호출하지 않는다: rerun은 제출과 스트리밍을
            # 서로 다른 script run으로 분할해, 프론트엔드 submittedRunScope가
            # 초기화되어 submit_mode="stop"의 ■ 중지 버튼이 렌더되지 않는다
            # (Playwright 실측: split-rerun 패턴 stop 버튼 0개 vs 동일 실행 패턴 1개).
            _start_streaming_turn(current_sid, query_text, turn_start=_t_submit)
            logger.debug(
                "[PERF] submit handler: setup took %.3fs",
                time.perf_counter() - _t_submit,
            )
            # 스트림 소비는 이 run의 타임라인 브랜치가 담당하므로 여기서 종료한다.
            return


def _friendly_stream_error(exc: Exception) -> str:
    """원시 예외를 사용자 친화 메시지로 매핑합니다 (lazy import로 순환 의존 회피)."""
    from ui.components.streaming import friendly_error_message

    return str(friendly_error_message(exc))


def _is_stale_ghost(aux: dict[str, Any], msg_id: str) -> bool:
    """다른 턴의 고스트 스냅샷이면 True (msg_id 불일치 시 폐기)."""
    owner = aux.get("ghost_msg_id")
    return owner is not None and owner != msg_id


def _current_page_annotations(sid: str) -> list[dict[str, Any]]:
    """현재 PDF 뷰어에 표시 중인 페이지의 주석 목록 스냅샷을 반환한다."""
    from ui.components.viewer import _page_scoped_annotations

    file_hash = SessionManager.get("file_hash", None, session_id=sid)
    annotations = resolve_pdf_annotations(sid, file_hash)
    try:
        current_page = max(
            1, int(SessionManager.get("current_page", 1, session_id=sid) or 1)
        )
    except (TypeError, ValueError):
        current_page = 1
    return _page_scoped_annotations(annotations, current_page)


def _should_skip_final_rerun(
    *,
    cancelled: bool,
    error_text: str | None,
    rendered_while_generating: bool = False,
    current_page_annotations_changed: bool = False,
) -> bool:
    """Clean finalize needs no st.rerun unless current-page highlights changed.

    The status line plus the reference list are already painted in-run by
    the ``finally`` tail, so the only pending change is the ``msg_type``
    streaming->general conversion for the current ``msg_id``. Cancelled
    (■ stop), error turns, turns whose sidebar/input chrome rendered while
    ``is_generating_answer`` was True (e.g. retry or sample-question runs),
    and turns that add/update/clear annotations on the currently displayed
    PDF page still rerun so the viewer reflects the updated highlights.
    """
    return (
        not cancelled
        and not error_text
        and not rendered_while_generating
        and not current_page_annotations_changed
    )


def _resolve_final_text(
    persisted_text: str, streamed_text: str, error_text: str | None
) -> tuple[str, bool]:
    """Select the body to persist and whether it replaced the streamed text.

    ``st.write_stream`` returns only what the live generator yielded. When a
    regeneration pass runs, the 1st-pass body was streamed but the 2nd-pass
    body (authoritative) arrives via aux state, so it must win. On error
    turns the aux partial body stays as the body and the friendly error
    string lives only in the error field; nothing is persisted when there
    is no partial body, so the render never paints the error twice.
    """
    if error_text:
        if persisted_text:
            return persisted_text, False
        if streamed_text and streamed_text != error_text:
            return streamed_text, False
        return "", False
    replaced = bool(persisted_text and persisted_text != streamed_text)
    return (persisted_text or streamed_text), replaced


def _render_streaming_with_write_stream(
    msg: dict[str, Any],
    current_sid: str,
    query: str,
    *,
    turn_settled: list[bool] | None = None,
) -> None:
    """st.write_stream 기반 스트리밍 렌더 (동기 조인).

    답변 위 단일 상태 슬롯에 진행 중 1줄 자막(위상 + 인용 개수)을 먼저 그리고,
    ``write_stream``이 그 아래에 텍스트를 표시한다. 완료 시 ``finally``에서
    상태 1줄을 완료형으로 유지하고 하단 참조 목록을 확정한다.
    ``submit_mode="stop"``과 호환되어 사용자가 중지 시 부분 응답이 표시되고
    영속화된다.
    """
    msg_id = msg.get("msg_id", "")
    model_name = SessionManager.get("last_selected_model", session_id=current_sid) or ""
    # Bind this render's persist to the generation at stream start
    # (round-3 interrogate pin): a conversation reset landing mid-stream
    # must not let the stale turn re-add itself afterwards.
    render_generation = _safe_session_generation(current_sid)

    aux_state: dict[str, Any] = {}
    stop_hit = False
    response = None
    stream_error: str | None = None
    body_ph: Any = None
    try:
        with st.chat_message("assistant", avatar=AVATARS["assistant"]):
            # 답변 위 상태 슬롯 (단일 1줄): 위상 + 인용 개수를 한 줄로 합쳐
            # 그린다. 2줄 분리는 금지 — 두 콜백이 공유 live 상태를 갱신하고
            # 항상 같은 슬롯에 1줄만 다시 그린다.
            status_ph = st.empty()
            thought_ph = st.empty()  # 사고 과정 실시간 렌더링용 슬롯
            live: dict[str, Any] = {
                "status": t("status_initial_search"),
                "elapsed": 0.0,
                "n_cit": 0,
            }

            def _repaint_live() -> None:
                status_ph.caption(
                    _live_status_line(
                        str(live["status"]),
                        float(live["elapsed"]),
                        int(live["n_cit"]),
                    )
                )

            _repaint_live()

            def _on_status(status_text: str, elapsed_sec: float) -> None:
                live["status"] = status_text
                live["elapsed"] = elapsed_sec
                _repaint_live()

            def _on_aux(aux: dict[str, Any]) -> None:
                # 인용 개수가 바뀌면 같은 1줄 자막에 합쳐 다시 그린다.
                # 실제 목록은 tail에서 하단에 1회 확정한다.
                if _is_stale_ghost(aux, msg_id):
                    return
                # Same referenceable criterion as the tail caption: {} holes
                # from gapped citations_add must not inflate the live count.
                n = sum(1 for c in as_list(aux.get("citations")) if is_referenceable(c))
                if n != live["n_cit"]:
                    live["n_cit"] = n
                    _repaint_live()

                current_thought = aux.get("thought", "")
                if current_thought:
                    thought_ph.markdown(
                        f"""<div style="color: #6c757d; font-size: 0.88rem; border-left: 2px solid #ced4da; padding-left: 8px; margin-bottom: 8px;">
                        💭 <i>Thinking...</i><br>{html.escape(current_thought[-300:])} ▌
                        </div>""",
                        unsafe_allow_html=True,
                    )

            # st.write_stream — 스트리밍 텍스트 표시
            # 같은 자리를 placeholder로 잡아 두면 완료 시 정리된 본문으로
            # 교체할 수 있다 (전체 rerun 없이 원문 메타토큰 제거).
            body_ph = st.empty()
            response = None
            _t_join = time.perf_counter()
            try:
                with body_ph.container():
                    response = st.write_stream(
                        _content_generator(
                            query,
                            model_name,
                            current_sid,
                            msg_id,
                            on_status=_on_status,
                            on_aux=_on_aux,
                        ),
                    )
            except Exception as exc:
                # 삼킴 금지: 사용자에게는 제네릭 메시지만 보이지만, 로그에는
                # 원본 traceback을 남긴다 (무로그 실패 방지).
                logger.exception("[CHAT] write_stream 소비 오류: %s", exc)
                stream_error = _friendly_stream_error(exc)
                response = stream_error
            finally:
                logger.info(
                    "[PERF] join-block msg_id=%s took %.3fs (sync write_stream join)",
                    msg_id,
                    time.perf_counter() - _t_join,
                )
                # 완료/예외/■ 중지(StopException — BaseException) 모두에서 실행되어
                # 잘못된 "생성 중" 잔상이 남지 않는다. 플레이스홀더는 매 run의 일시 요소.
                aux_state = SessionManager.get(_AUX_STATE_KEY, {}, current_sid) or {}
                if _is_stale_ghost(aux_state, msg_id):
                    # Generator never ran this turn (e.g. StopException
                    # before first pull): the slot still holds the previous
                    # turn's ghost snapshot. Persist nothing from it —
                    # _on_aux already applies this guard live; the final
                    # read must too (round-1 interrogate pin).
                    aux_state = {}
                # Tail 확정: 정상 완료 시에만 답변 위 1줄 자막을 완료형으로 유지 + 하단 참조 목록.
                # 본문은 write_stream이 이미 그렸고, 완료 메시지와 동일 슬롯
                # 순서(상태 1줄 → 본문 → 목록)에 목록을 확정한다.
                # 중단(StopException/cancel)이나 예외 턴은 잔상 방지를 위해 자막을 비운다.
                _has_exc = sys.exc_info()[0] is not None
                _cancel_pending = bool(
                    SessionManager.get("generation_cancel", False, current_sid)
                )
                if not _has_exc and not _cancel_pending:
                    tail_line = _final_status_line(
                        aux_state.get("process_steps"),
                        aux_state.get("citations"),
                        aux_state.get("metrics"),
                    )
                    if tail_line:
                        status_ph.caption(tail_line)
                    else:
                        status_ph.empty()
                else:
                    status_ph.empty()
                thought_ph.empty()
                if aux_state and (
                    aux_state.get("documents") or aux_state.get("citations")
                ):
                    render_reference_list(
                        msg_id,
                        aux_state.get("documents"),
                        aux_state.get("citations"),
                    )
    except StopException:
        stop_hit = True  # ■ 사용자 중지 — 부분 응답 영속화 후 rerun으로 확정 렌더
    except BaseException as exc:
        # Stop 외 BaseException은 취소가 아닌 에러로 보존한다.
        logger.exception("[CHAT] write_stream 소비 중 BaseException: %s", exc)
        stream_error = _friendly_stream_error(Exception(f"{type(exc).__name__}: {exc}"))
        response = stream_error

    # chat_message 블록 바깥 — 메시지 영속화
    cancelled = stop_hit or bool(
        SessionManager.get("generation_cancel", False, current_sid)
    )
    error_text = aux_state.get("error")
    if error_text:
        final_error: str | None = _friendly_stream_error(Exception(error_text))
    else:
        final_error = stream_error

    final_text, content_replaced = _resolve_final_text(
        aux_state.get("content") or "",
        str(response) if response else "",
        final_error,
    )
    # 영속화 시점에 display HTML을 1회만 선계산하여 타임라인 Rerun 시 O(1) 마운트 지원
    cached_processed = None
    if final_text and not final_error:
        cached_processed = format_chat_display_text(final_text, is_assistant=True)
        if body_ph is not None:
            body_ph.markdown(cached_processed, unsafe_allow_html=True)

    _t_persist = time.perf_counter()
    if not _generation_unchanged(current_sid, render_generation):
        logger.info(
            "[CHAT] 세대 변경 감지 — 리셋된 턴의 메시지 영속화 생략 msg_id=%s", msg_id
        )
    else:
        SessionManager.add_message(
            "assistant",
            final_text,
            msg_type="general",
            msg_id=msg_id,
            thought=aux_state.get("thought", ""),
            documents=aux_state.get("documents", []),
            metrics=aux_state.get("metrics", {}),
            citations=aux_state.get("citations", []),
            process_steps=aux_state.get("process_steps", [])[-10:],
            processed_content=cached_processed,
            cancelled=cancelled,
            error=final_error,
            session_id=current_sid,
        )
    logger.info(
        "[PERF] live persist took %.3fs (%d docs, %d citations)",
        time.perf_counter() - _t_persist,
        len(aux_state.get("documents", []) or []),
        len(aux_state.get("citations", []) or []),
    )
    if _generation_unchanged(current_sid, render_generation):
        _clear_aux_state(current_sid)
    SessionManager.finish_generation_turn(current_sid)
    if turn_settled is not None:
        turn_settled[0] = True
    _t_fin = time.perf_counter()
    prev_page_annotations = _current_page_annotations(current_sid)
    _finalize_pdf_side_effects(current_sid, msg_id)
    next_page_annotations = _current_page_annotations(current_sid)
    current_page_annotations_changed = next_page_annotations != prev_page_annotations
    logger.info("[PERF] finalize took %.3fs", time.perf_counter() - _t_fin)

    rendered_while_generating = bool(
        SessionManager.get("_ui_rendered_while_generating", False, current_sid)
    )
    SessionManager.set("_ui_rendered_while_generating", False, session_id=current_sid)

    # Terminalize (Task3): clean finalize already painted the single status line
    # + reference list in-run, so skip st.rerun() when the only pending change is
    # msg_type streaming->general for this msg_id. When the visible PDF page's
    # annotations changed, rerun so the viewer column paints/clears highlights.
    if (
        _should_skip_final_rerun(
            cancelled=cancelled,
            error_text=final_error,
            rendered_while_generating=rendered_while_generating,
            current_page_annotations_changed=current_page_annotations_changed,
        )
        and not content_replaced
    ):
        SessionManager.set("stream_finalized_no_rerun", msg_id, session_id=current_sid)
        logger.info(
            "[PERF] rerun skipped msg_id=%s (in-run completed)",
            msg_id,
        )
        return

    # ■ 중지 및 오류 턴은 부분 응답 확정 및 입력창 활성화를 위해 rerun 수행
    # Task 0 instrumentation: st.rerun()은 RerunException을 발생시켜 호출 시간
    # 측정이 항상 ~0ms가 되므로, wall 측정은 다음 script run으로 이월한다.
    _turn_start = SessionManager.get("perf_turn_start", None, current_sid)
    try:
        _turn_sec = (
            time.perf_counter() - float(_turn_start)
            if _turn_start is not None
            else -1.0
        )
    except (TypeError, ValueError):
        _turn_sec = -1.0
    if _turn_sec >= 0:
        logger.info("[PERF] turn msg_id=%s elapsed_sec=%.3fs", msg_id, _turn_sec)
    SessionManager.set("perf_rerun_start", time.perf_counter(), session_id=current_sid)
    SessionManager.set("perf_rerun_msg_id", msg_id, session_id=current_sid)
    logger.info("[PERF] rerun scheduled msg_id=%s", msg_id)
    st.rerun()


# isort: off
from ui.components.chat_references import (  # noqa: E402
    _handle_page_jump,
    _render_references_content,
    is_referenceable,
    normalize_excerpt,
    ordered_reference_entries,
    render_generation_expander,
    render_reference_list,
)
from ui.components.chat_build import (  # noqa: E402
    _cancel_rebuild,
    _render_build_progress_block,
    _render_build_progress_fragment,
    _render_guidance_panel,
)
# isort: on

# P3 분리된 모듈의 재-export 목록: 본 모듈의 공개 API로 유지한다
# (F401 의도적 무시 — 내부 호출자는 본문에서 재-export된 이름을 사용).
__all__ = [
    "_cancel_rebuild",
    "_friendly_stream_error",
    "_handle_page_jump",
    "_render_build_progress_block",
    "_render_build_progress_fragment",
    "_render_guidance_panel",
    "_render_references_content",
    "_render_unified_timeline",
    "_retry_stopped_answer",
    "get_stopped_answer_actions",
    "_resolve_chat_input_state",
    "normalize_excerpt",
    "render_chat_input_area",
    "render_chat_messages_area",
    "render_generation_expander",
    "render_reference_list",
    "render_message",
    "report_rerun_wall_if_pending",
]
