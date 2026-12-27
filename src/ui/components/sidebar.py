"""
Sidebar settings and management component.
(Accessibility: CSS classes instead of label_visibility="collapsed")
"""

import re
from collections.abc import Callable

import streamlit as st

from common.config import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_OLLAMA_MODEL,
    ENABLE_VECTOR_CACHE,
    GRADING_ENABLED,
    OLLAMA_NUM_PREDICT,
    OLLAMA_TEMPERATURE,
    OLLAMA_THINKING,
    QUERY_CACHE_ENABLED,
    RERANKER_ENGINE,
)
from core.session import SessionManager
from ui.strings import set_lang, t
from ui.widget_keys import (
    CONFIRM_RESET_PENDING_KEY,
    GRADING_TOGGLE_KEY,
    LANGUAGE_SELECTOR_KEY,
    MAX_TOKENS_SLIDER_KEY,
    QUERY_CACHE_TOGGLE_KEY,
    RERANKER_ENGINE_SELECT_KEY,
    SETTINGS_DIALOG_OPEN_KEY,
    SETTINGS_DRAFT_GENERATION_KEY,
    TEMPERATURE_SLIDER_KEY,
    THINKING_TOGGLE_KEY,
    VECTOR_CACHE_TOGGLE_KEY,
    reset_all_key,
)

_LANG_OPTIONS: dict[str, str] = {"한국어": "ko", "English": "en"}

# UX-7: parameter-size token in model IDs (e.g. "4b", "70B").
_SIZE_TOKEN_RE = re.compile(r"(\d+(?:\.\d+)?)\s*b", re.IGNORECASE)


def format_llm_option(model_id: str) -> str:
    """UX-7: raw ID + role badge for display (stored value stays raw).

    Size token (``4b``/``70B``) → ``"4B · <badge>"`` suffix; 8B and below
    gets the fast/light badge, above gets high-capability. IDs without a
    size token render raw (no guessing).
    """
    raw = str(model_id)
    match = _SIZE_TOKEN_RE.search(raw)
    if match is None:
        return raw
    try:
        size = float(match.group(1))
    except ValueError:
        return raw
    badge = t("model_badge_fast") if size <= 8 else t("model_badge_standard")
    return f"{raw} · {match.group(1)}B · {badge}"


def resolve_model_option(value: object) -> str:
    """Recover the raw Ollama model id from a selectbox value.

    Streamlit serializes selectbox state through ``format_func``. In an
    ``on_change`` callback the widget key can still hold the formatted label
    (for example ``"qwen3:4b… · 4B · fast"``). Feeding that label to Ollama
    fails with ``invalid model name``. ``format_llm_option`` appends badges
    after ``" · "``, so the id is everything before the first separator.
    """
    return str(value or "").strip().split(" · ", 1)[0]


def on_language_change(label: str | None = None) -> None:
    """LANG 단일 토글 콜백: 셀렉터 읽기 → 스토어 + strings.LANG에 반영."""
    raw = label if label is not None else st.session_state.get(LANGUAGE_SELECTOR_KEY)
    code = _LANG_OPTIONS.get(str(raw), "en")
    SessionManager.set("ui_lang", code)
    set_lang(code)


def _draft_key(base: str) -> str:
    """Bind a widget to the current dialog opening, not to a previous draft."""
    generation = int(st.session_state.get(SETTINGS_DRAFT_GENERATION_KEY, 0))
    return f"{base}_d{generation}"


def _bump_draft_generation() -> None:
    """Discard the current draft by retiring its widget keys."""
    generation = int(st.session_state.get(SETTINGS_DRAFT_GENERATION_KEY, 0))
    st.session_state[SETTINGS_DRAFT_GENERATION_KEY] = generation + 1


def _close_settings() -> None:
    """Close the modal and retire any uncommitted widget values."""
    st.session_state[SETTINGS_DIALOG_OPEN_KEY] = False
    _bump_draft_generation()


def _on_settings_dismiss() -> None:
    """X/ESC closes the dialog and discards the draft like Cancel."""
    _close_settings()


def _request_reset_confirm() -> None:
    """Defer the reset confirmation to app scope (one dialog per script run)."""
    st.session_state[CONFIRM_RESET_PENDING_KEY] = True
    _close_settings()
    st.rerun()


def _apply_settings_draft(
    model_selector_callback,
    embedding_selector_callback,
) -> None:
    """Commit every staged widget value to live settings."""
    on_language_change(st.session_state.get(_draft_key(LANGUAGE_SELECTOR_KEY)))
    if callable(model_selector_callback):
        model_selector_callback(st.session_state.get(_draft_key("model_selector")))
    if callable(embedding_selector_callback):
        embedding_selector_callback(
            st.session_state.get(_draft_key("embedding_model_selector"))
        )
    ENABLE_VECTOR_CACHE.set(st.session_state.get(_draft_key(VECTOR_CACHE_TOGGLE_KEY)))
    QUERY_CACHE_ENABLED.set(st.session_state.get(_draft_key(QUERY_CACHE_TOGGLE_KEY)))
    RERANKER_ENGINE.set(st.session_state.get(_draft_key(RERANKER_ENGINE_SELECT_KEY)))
    GRADING_ENABLED.set(st.session_state.get(_draft_key(GRADING_TOGGLE_KEY)))
    OLLAMA_TEMPERATURE.set(st.session_state.get(_draft_key(TEMPERATURE_SLIDER_KEY)))
    OLLAMA_NUM_PREDICT.set(st.session_state.get(_draft_key(MAX_TOKENS_SLIDER_KEY)))
    OLLAMA_THINKING.set(st.session_state.get(_draft_key(THINKING_TOGGLE_KEY)))


def _slider_default(value: float, lo: float, hi: float, step: float) -> float:
    """Snap a configured value onto the slider grid and clamp it to range."""
    snapped = round(lo + round((value - lo) / step) * step, 10)
    return min(max(snapped, lo), hi)


def _reset_runtime_settings() -> None:
    for setting in (
        ENABLE_VECTOR_CACHE,
        QUERY_CACHE_ENABLED,
        GRADING_ENABLED,
        RERANKER_ENGINE,
        OLLAMA_TEMPERATURE,
        OLLAMA_NUM_PREDICT,
        OLLAMA_THINKING,
    ):
        setting.reset()


def _render_sidebar_logo():
    """Render the brand logo at the top of the sidebar (C8: theme-driven CSS)."""
    st.markdown(
        """
<div class="rag-brand">
    <div class="rag-brand__name">GraphRAG-Ollama</div>
    <div class="rag-brand__sub">Local RAG · PDF Chat</div>
</div>
""",
        unsafe_allow_html=True,
    )


def _render_upload_section(file_uploader_callback, is_generating: bool) -> None:
    """PDF uploader stays in the sidebar; the rest of the settings move to the modal."""
    is_building = bool(SessionManager.get("is_building_rag", False))
    upload_help = (
        t("sidebar_upload_locked_generating_help")
        if is_generating
        else t("sidebar_upload_help")
    )
    with st.container(border=True):
        st.file_uploader(
            t("sidebar_upload_label"),
            type="pdf",
            key="pdf_uploader",
            on_change=file_uploader_callback,
            help=upload_help,
            disabled=is_generating or is_building,
        )
        # [COLLECTION] 업로더 바로 아래 문서 컬렉션 목록 (풀이 비었으면 생략).
        # lazy import: doc_list → common 체인의 사이드바 순환 임포트 방지.
        from ui.components.doc_list import render_doc_list

        render_doc_list()


def _open_settings_dialog(
    model_selector_callback,
    embedding_selector_callback,
    new_chat_callback,
    refresh_models_callback,
    is_generating: bool,
    is_swapping_model: bool,
    current_file_name,
    available_models,
    ollama_reachable: bool | None,
) -> None:
    """Mount the centered settings modal (shared by idle and generating paths)."""
    dialog = st.dialog(
        t("sidebar_settings"),
        width="medium",
        position="center",
        on_dismiss=_on_settings_dismiss,
    )
    dialog(_render_settings_modal)(
        model_selector_callback,
        embedding_selector_callback,
        new_chat_callback,
        refresh_models_callback,
        is_generating,
        is_swapping_model,
        current_file_name,
        available_models,
        ollama_reachable,
    )


@st.fragment
def _render_settings_opener_fragment(
    model_selector_callback,
    embedding_selector_callback,
    new_chat_callback,
    refresh_models_callback,
    is_swapping_model: bool,
    current_file_name,
    available_models,
    ollama_reachable: bool | None,
) -> None:
    """Idle Settings entry: a fragment rerun mounts the dialog without a full app rerun.

    A full-app rerun replays the sidebar, PDF viewer and chat timeline before
    the modal paints; a fragment rerun repaints only this button and mounts the
    dialog. This entry is only rendered while idle: during generation the
    sidebar renders the app-scoped button in ``render_settings_content``,
    because Streamlit does not let a fragment rerun preempt an active script
    run (the click would queue behind the streaming join and the locked modal
    would not open until the turn ended).
    """
    if st.button(
        t("sidebar_settings"),
        width="stretch",
        type="secondary",
        icon=":material/settings:",
        help=t("sidebar_settings_help"),
        key="settings_dialog_button",
    ):
        _bump_draft_generation()
        st.session_state[SETTINGS_DIALOG_OPEN_KEY] = True
    if st.session_state.get(SETTINGS_DIALOG_OPEN_KEY, False):
        _open_settings_dialog(
            model_selector_callback,
            embedding_selector_callback,
            new_chat_callback,
            refresh_models_callback,
            False,
            is_swapping_model,
            current_file_name,
            available_models,
            ollama_reachable,
        )


def render_settings_content(
    file_uploader_callback,
    model_selector_callback,
    embedding_selector_callback,
    new_chat_callback=None,
    refresh_models_callback=None,
    is_generating=False,
    is_swapping_model=False,
    current_file_name=None,
    current_embedding_model=None,
    available_models=None,
    ollama_reachable: bool | None = None,
):
    """Render the sidebar entry point: brand, uploader, and the settings button."""
    set_lang(str(SessionManager.get("ui_lang", "en") or "en"))
    _render_sidebar_logo()
    if is_swapping_model:
        st.info(t("sidebar_switching"))
    _render_upload_section(file_uploader_callback, is_generating)
    if is_generating:
        # App-scoped on purpose: a full-app rerun preempts the active streaming
        # run, so the locked modal opens immediately (a fragment rerun would
        # queue behind the streaming join). Distinct key from the idle fragment
        # button keeps this widget app-scoped. The lock reason lives in the
        # button tooltip and the locked modal caption (not an inline sidebar
        # caption, which shifted the layout and duplicated the dialog text).
        if st.button(
            t("sidebar_settings"),
            width="stretch",
            type="secondary",
            icon=":material/settings:",
            help=t("sidebar_settings_locked_generating_help"),
            key="settings_dialog_button_generating",
        ):
            _bump_draft_generation()
            st.session_state[SETTINGS_DIALOG_OPEN_KEY] = True
    else:
        _render_settings_opener_fragment(
            model_selector_callback,
            embedding_selector_callback,
            new_chat_callback,
            refresh_models_callback,
            is_swapping_model,
            current_file_name,
            available_models,
            ollama_reachable,
        )


def _render_settings_internal(
    model_selector_callback,
    embedding_selector_callback,
    new_chat_callback,
    refresh_models_callback,
    is_generating,
    is_swapping_model,
    current_file_name,
    available_models,
    ollama_reachable: bool | None = None,
    reset_callback: Callable[[], None] | None = None,
):
    # LANG 단일 배선: 스토어 값이 매 렌더 strings 활성 언어를 결정한다.
    set_lang(str(SessionManager.get("ui_lang", "en") or "en"))
    """Render the settings section logic (accessibility-optimized)."""
    safe_models = available_models if isinstance(available_models, list) else []
    is_building = bool(SessionManager.get("is_building_rag", False))

    # DEFECT #6: loading indicator while the LLM model is being swapped.
    if is_swapping_model:
        st.info(t("sidebar_switching"))

    st.caption(t("settings_intro"))
    left, right = st.columns([1, 1], gap="large")
    with left:
        st.caption(t("settings_group_model"))
        # UI 언어 토글 (단일 콜백 on_language_change 경유)
        current_lang = str(SessionManager.get("ui_lang", "en") or "en")
        lang_labels = list(_LANG_OPTIONS.keys())
        try:
            lang_idx = list(_LANG_OPTIONS.values()).index(current_lang)
        except ValueError:
            lang_idx = 1
        st.selectbox(
            t("sidebar_language"),
            lang_labels,
            index=lang_idx,
            key=_draft_key(LANGUAGE_SELECTOR_KEY),
            help=t("sidebar_language_help"),
            disabled=is_generating,
        )

        # 모델 설정 그룹
        from core.model_catalog import get_filtered_models

        filtered = get_filtered_models(safe_models)
        actual_llms = filtered["llm"]
        actual_embeddings = filtered["embedding"]

        # LLM 선택
        last_model = SessionManager.get("last_selected_model") or DEFAULT_OLLAMA_MODEL
        if last_model not in actual_llms:
            last_model = actual_llms[0]
        try:
            def_idx = actual_llms.index(last_model)
        except ValueError:
            def_idx = 0

        st.selectbox(
            t("sidebar_llm_label"),
            actual_llms,
            index=def_idx,
            key=_draft_key("model_selector"),
            format_func=format_llm_option,
            help=t("sidebar_llm_help"),
            disabled=is_generating or is_swapping_model or not ollama_reachable,
        )

        if not ollama_reachable:
            st.caption(t("sidebar_ollama_hint"))

        # 모델 새로고침 (Ollama에서 모델 목록 재조회 — 보조 동작이므로 하향)
        if (
            st.button(
                t("sidebar_refresh"),
                width="content",
                type="secondary",
                help=t("sidebar_refresh_help"),
                key="refresh_models_btn",
                disabled=is_generating,
            )
            and refresh_models_callback
        ):
            refresh_models_callback()

        # 임베딩 선택
        current_emb = (
            SessionManager.get("last_selected_embedding_model")
            or DEFAULT_EMBEDDING_MODEL
        )
        if current_emb not in actual_embeddings:
            current_emb = actual_embeddings[0]
        try:
            emb_idx = actual_embeddings.index(current_emb)
        except ValueError:
            emb_idx = 0

        st.selectbox(
            t("sidebar_embedding_label"),
            actual_embeddings,
            index=emb_idx,
            key=_draft_key("embedding_model_selector"),
            help=t("sidebar_embedding_help"),
            disabled=is_generating or is_swapping_model or not ollama_reachable,
        )

    with right:
        st.caption(t("settings_group_behavior"))
        st.toggle(
            t("setting_vector_cache"),
            value=bool(ENABLE_VECTOR_CACHE.get()),
            key=_draft_key(VECTOR_CACHE_TOGGLE_KEY),
            help=t("setting_vector_cache_help"),
            disabled=is_generating,
        )
        st.toggle(
            t("setting_query_cache"),
            value=bool(QUERY_CACHE_ENABLED.get()),
            key=_draft_key(QUERY_CACHE_TOGGLE_KEY),
            help=t("setting_query_cache_help"),
            disabled=is_generating,
        )
        engine_options = ["auto", "flashrank", "semantic"]
        engine = str(RERANKER_ENGINE.get())
        st.selectbox(
            t("setting_reranker_engine"),
            engine_options,
            index=engine_options.index(engine) if engine in engine_options else 0,
            key=_draft_key(RERANKER_ENGINE_SELECT_KEY),
            help=t("setting_reranker_engine_help"),
            disabled=is_generating,
        )
        st.toggle(
            t("setting_grading"),
            value=bool(GRADING_ENABLED.get()),
            key=_draft_key(GRADING_TOGGLE_KEY),
            help=t("setting_grading_help"),
            disabled=is_generating,
        )
        # 생성 파라미터 (common.config RuntimeSettings): 적용은 Save 시점 1회.
        st.slider(
            t("setting_temperature"),
            min_value=0.0,
            max_value=2.0,
            step=0.05,
            value=_slider_default(float(OLLAMA_TEMPERATURE.get()), 0.0, 2.0, 0.05),
            key=_draft_key(TEMPERATURE_SLIDER_KEY),
            help=t("setting_temperature_help"),
            disabled=is_generating,
        )
        st.slider(
            t("setting_max_tokens"),
            min_value=256,
            max_value=16384,
            step=256,
            value=int(
                _slider_default(float(OLLAMA_NUM_PREDICT.get()), 256.0, 16384.0, 256.0)
            ),
            key=_draft_key(MAX_TOKENS_SLIDER_KEY),
            help=t("setting_max_tokens_help"),
            disabled=is_generating,
        )
        st.toggle(
            t("setting_thinking"),
            value=bool(OLLAMA_THINKING.get()),
            key=_draft_key(THINKING_TOGGLE_KEY),
            help=t("setting_thinking_help"),
            disabled=is_generating,
        )

    # 실행 동작(왼쪽)과 설정 커밋 동작(오른쪽)을 구분선으로 분리한다.
    st.divider()
    sid = SessionManager.get_session_id()
    actions_left, rule, actions_right = st.columns([1, 0.02, 1], gap="small")
    with actions_left, st.container(horizontal=True, horizontal_alignment="left"):
        if (
            st.button(
                t("sidebar_new_chat"),
                width="content",
                type="secondary",
                help=t("sidebar_new_chat_help"),
                key="new_chat_btn",
                disabled=is_generating or is_building,
            )
            and new_chat_callback
        ):
            new_chat_callback()
            _close_settings()
            st.rerun()
        if st.button(
            t("sidebar_reset"),
            width="content",
            type="secondary",
            help=t("sidebar_reset_help"),
            key=reset_all_key(sid),
            disabled=is_generating or is_building,
        ):
            if reset_callback:
                reset_callback()
            else:
                _confirm_reset_all()
    with rule:
        st.markdown('<div class="rag-settings-divider"></div>', unsafe_allow_html=True)
    with actions_right, st.container(horizontal=True, horizontal_alignment="right"):
        if st.button(
            t("settings_save"),
            width="content",
            type="primary",
            help=t("settings_save_help"),
            key="settings_save_btn",
            disabled=is_generating,
        ):
            _apply_settings_draft(model_selector_callback, embedding_selector_callback)
            _close_settings()
            st.rerun()
        if st.button(
            t("settings_cancel"),
            width="content",
            type="secondary",
            help=t("settings_cancel_help"),
            key="settings_cancel_btn",
            disabled=is_generating,
        ):
            _close_settings()
            st.rerun()


def _render_settings_modal(
    model_selector_callback,
    embedding_selector_callback,
    new_chat_callback,
    refresh_models_callback,
    is_generating: bool,
    is_swapping_model: bool,
    current_file_name,
    available_models,
    ollama_reachable: bool | None,
) -> None:
    """Body of the compact centered settings dialog."""
    if is_generating:
        st.caption(t("sidebar_locked_generating"))
    # Refresh Models writes this key; read it here so a dialog-fragment rerun
    # sees the new list without waiting for the full app to rerun.
    # We MUST check reachability even when models are cached, because
    # available_models_list being cached does not guarantee Ollama is up.
    # The resolver always returns the current reachability status.
    from core._loaders import resolve_available_models_for_ui

    models = st.session_state.get("available_models_list") or available_models
    if models and ollama_reachable is not None:
        reachable = ollama_reachable
    else:
        # Resolve the model list only now that the dialog is actually open.
        # The resolver stays import-light and non-blocking: core._loaders no
        # longer imports langchain_ollama at load (its embedding subclass is
        # built lazily), so this path adds no ~2.9s import to the click.
        # A cached model list is not a reachability signal: unknown
        # reachability must still come from the resolver.
        resolved_models, reachable = resolve_available_models_for_ui()
        if not models:
            models = resolved_models
            st.session_state["available_models_list"] = models
    _render_settings_internal(
        model_selector_callback,
        embedding_selector_callback,
        new_chat_callback,
        refresh_models_callback,
        is_generating,
        is_swapping_model,
        current_file_name,
        models,
        bool(reachable),
        reset_callback=_request_reset_confirm,
    )


def render_pending_dialogs(
    model_selector_callback,
    embedding_selector_callback,
    new_chat_callback,
    refresh_models_callback,
    is_generating: bool = False,
    is_swapping_model: bool = False,
    current_file_name=None,
    available_models=None,
    ollama_reachable: bool | None = None,
) -> None:
    """Render at most one queued modal from the app scope.

    Streamlit allows only one dialog per script run. The reset confirmation
    wins over the settings modal. While generating, the settings dialog is
    created here, outside ``st.sidebar``, so it renders centered over the main
    app; the idle settings dialog is mounted in place by the idle opener
    fragment instead (fast path that skips the full app rerun).
    """
    if st.session_state.pop(CONFIRM_RESET_PENDING_KEY, False):
        st.session_state[SETTINGS_DIALOG_OPEN_KEY] = False
        # 제목은 호출 시점 언어로 생성한다 (모듈 import 시점에 고정되지 않게).
        st.dialog(t("sidebar_reset_title"))(_confirm_reset_all)()
        return
    if not is_generating or not st.session_state.get(SETTINGS_DIALOG_OPEN_KEY, False):
        return
    _open_settings_dialog(
        model_selector_callback,
        embedding_selector_callback,
        new_chat_callback,
        refresh_models_callback,
        is_generating,
        is_swapping_model,
        current_file_name,
        available_models,
        ollama_reachable,
    )


def _confirm_reset_all() -> None:
    """파괴적 동작 전 사용자 확인 모달"""
    st.warning(t("sidebar_reset_body"))
    col_cancel, col_confirm = st.columns(2)
    with col_cancel:
        # @st.dialog 내부 버튼 클릭은 다이얼로그 프래그먼트만 재실행하므로
        # 모달을 닫기 위해 앱 스코프 st.rerun()을 명시 호출한다.
        if st.button(
            t("sidebar_cancel"),
            width="stretch",
            key="reset_confirm_cancel_btn",
        ):
            st.rerun()
    with col_confirm:
        # SessionManager 초기화 후 모달 종료 및 UI 전체 상태(UIBridge) 동기화를 위해
        # 반드시 앱 스코프 st.rerun()을 호출한다.
        if st.button(
            t("sidebar_confirm_reset"),
            width="stretch",
            type="primary",
            key="reset_confirm_btn",
        ):
            SessionManager.reset_all_state()
            _reset_runtime_settings()
            # 위젯 키는 스토어 초기화의 영향을 받지 않는다. 남겨두면 언어·PDF·모델
            # 셀렉터가 이전 값을 계속 표시하므로 세션 상태까지 비운 뒤 재마운트한다.
            st.session_state.clear()
            st.rerun()
