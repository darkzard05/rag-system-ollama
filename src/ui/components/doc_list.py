"""Sidebar document-collection list (multi-document management).

세션 ``doc_pool``을 업로더 아래에 그린다: 각 문서는 활성 문서로 전환하거나
삭제할 수 있다. 크로스 문서 질의는 아직 범위 밖이며, 전환은 단일 활성 문서
포인터를 목적 문서로 옮기는 동작이다(activate_doc — 대화는 새 업로드와
동일하게 리셋된다).

Callbacks are module-level and SessionManager-first (doc_analysis/actions.py
contract) so they stay unit-testable; widget keys come from ui.widget_keys
factories. The async retriever retirement on delete is scheduled through
``run_in_background_worker`` — UI callbacks never block on core awaits.
"""

from __future__ import annotations

import contextlib

import streamlit as st
from streamlit.errors import StreamlitAPIException

from core.session import SessionManager
from ui.components.common import navigate_to_page
from ui.strings import t
from ui.widget_keys import (
    PDF_TARGET_PAGE_KEY,
    doc_delete_key,
    doc_reindex_key,
    doc_switch_key,
)


def on_switch_doc(file_hash: str) -> None:
    """활성 문서를 doc_pool 항목으로 전환한다 (모듈 레벨 콜백)."""
    sid = SessionManager.get_session_id()
    if not SessionManager.activate_doc(file_hash, session_id=sid):
        return
    # 새 문서는 항상 1페이지부터 (업로드 경로와 동일한 단일 경로). 일회성
    # 점프 토큰의 UI 미러가 새 문서에서 stale jump하지 못하게 제거한다.
    navigate_to_page(1)
    with contextlib.suppress(AttributeError, RuntimeError, StreamlitAPIException):
        st.session_state.pop(PDF_TARGET_PAGE_KEY, None)


def on_delete_doc(file_hash: str) -> None:
    """문서를 풀에서 삭제하고 리트리버를 공유 풀에서 퇴역시킨다 (모듈 레벨 콜백).

    삭제된 문서가 활성이었다면 남는 항목 중 ready 항목을 우선으로 폴백
    활성화하고, 남은 항목이 없으면 세션을 문서 없음 상태로 리셋한다.
    """
    sid = SessionManager.get_session_id()
    was_active = SessionManager.get("file_hash", session_id=sid) == file_hash
    SessionManager.remove_doc_from_pool(file_hash, session_id=sid)
    # 코어 async 호출은 콜백을 막지 않도록 백그라운드 워커로 예약한다.
    # (해시 키는 모든 임베더 변형을 함께 정리한다 — unregister_retrievers.)
    from common.utils import run_in_background_worker
    from core.resource_manager import get_resource_manager

    run_in_background_worker(
        get_resource_manager().unregister_retrievers(file_hash), sid
    )
    if not was_active:
        return
    remaining = SessionManager.get_doc_pool(session_id=sid)
    fallback = next((e for e in remaining if e.get("ready")), None)
    if fallback is None and remaining:
        fallback = remaining[0]
    if fallback is not None:
        on_switch_doc(str(fallback["file_hash"]))
    else:
        SessionManager.reset_for_new_file(sid)


def on_reindex_doc(file_hash: str) -> None:
    """활성 문서의 인덱스를 강제 재구축한다 (모듈 레벨 콜백).

    문서의 디스크 벡터 캐시(모든 임베더 변형)를 purge한 뒤 표준 재빌드
    시퀀스(on_retry)를 요청한다. 다음 메인 루프 디스패치가 캐시 미스로
    저장된 PDF에서 다시 인덱싱하고, fresh_build 커밋 경로가
    그래프/쿼리/grade 캐시를 스스로 무효화한다. 대화는 유지된다(문서
    신원이 바뀌지 않으므로 참조 점프는 여전히 유효). 활성 문서가
    아니게 된 뒤 도착한 stale 클릭은 거부한다.
    """
    sid = SessionManager.get_session_id()
    if SessionManager.get("file_hash", session_id=sid) != file_hash:
        return
    from cache.vector_cache import purge_vector_cache
    from ui.components.doc_analysis.actions import on_retry

    purge_vector_cache(file_hash)
    on_retry(sid)


def render_doc_list() -> None:
    """업로더 아래에 세션 문서 컬렉션 목록을 렌더한다 (풀이 비었으면 생략)."""
    sid = SessionManager.get_session_id()
    pool = SessionManager.get_doc_pool(session_id=sid)
    if not pool:
        return
    active_hash = SessionManager.get("file_hash", session_id=sid)
    # 빌드/생성 중에는 포인터를 쓰지 않는다: 업로더와 동일한 잠금 규칙.
    locked = bool(
        SessionManager.get("is_building_rag", False, session_id=sid)
        or SessionManager.get("is_generating_answer", False, session_id=sid)
    )
    st.caption(t("doc_list_title"))
    for entry in pool:
        file_hash = str(entry.get("file_hash") or "")
        if not file_hash:
            continue
        is_active = file_hash == active_hash
        label_parts = [str(entry.get("file_name") or f"{file_hash[:8]}…")]
        pages = entry.get("total_pages")
        if pages:
            label_parts.append(t("doc_pages_fmt").format(n=int(pages)))
        if not entry.get("ready"):
            label_parts.append(t("doc_pending"))
        if is_active:
            label_parts.append(f":green[{t('doc_active_badge')}]")
        col_label, col_action, col_delete = st.columns([0.56, 0.22, 0.22])
        col_label.caption(" · ".join(label_parts))
        if is_active:
            # 재인덱스는 활성 ready 문서 전용: 빌드 파이프라인이 세션 상태
            # (pdf_file_path/build_state)에 묶여 있어 비활성 문서는 병렬
            # 빌드할 수 없고, non-ready 문서는 빌드 패널의 재시도가 이미
            # 같은 경로를 커버한다.
            if entry.get("ready"):
                col_action.button(
                    t("doc_reindex"),
                    key=doc_reindex_key(sid, file_hash),
                    on_click=on_reindex_doc,
                    args=(file_hash,),
                    disabled=locked,
                    width="stretch",
                    icon=":material/cached:",
                    help=t("doc_reindex_help"),
                )
        else:
            col_action.button(
                t("doc_switch"),
                key=doc_switch_key(sid, file_hash),
                on_click=on_switch_doc,
                args=(file_hash,),
                disabled=locked,
                width="stretch",
                icon=":material/swap_call:",
            )
        col_delete.button(
            t("doc_delete"),
            key=doc_delete_key(sid, file_hash),
            on_click=on_delete_doc,
            args=(file_hash,),
            disabled=locked,
            width="stretch",
            icon=":material/delete:",
        )
