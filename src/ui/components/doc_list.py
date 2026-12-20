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
from ui.widget_keys import PDF_TARGET_PAGE_KEY, doc_delete_key, doc_switch_key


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
        col_label, col_switch, col_delete = st.columns([0.56, 0.22, 0.22])
        col_label.caption(" · ".join(label_parts))
        if not is_active:
            col_switch.button(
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
