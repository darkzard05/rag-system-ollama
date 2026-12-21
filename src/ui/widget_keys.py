"""Central registry for Streamlit widget keys and session-state keys.

Single source of truth for:
- Widget-key factories (e.g. ``cancel_rebuild_key``).
- The interactive-key protection set consumed by ``UIBridge.sync_session()``
  (see ``ui/bridge.py``).
- Named session-state keys that were previously scattered as bare string
  literals (C7), so every key has one definition to grep and change.

Transient widget keys (cancel/retry/reset) are intentionally NOT part of
``INTERACTIVE_KEYS``: they are bound to buttons whose widget state is
re-created identically on every rerun, and the session store never writes to
them (``SessionManager.set``/``add_message`` never touch these keys), so
``sync_session()`` can never overwrite them. Adding them to the protection set
would only add needless snapshot/restore work and could resurrect a stale
clicked state after a sync.

Note: ``sync_session()`` no longer snapshots/restores widget keys (``UIBridge``
removed that block — Streamlit 1.54 forbids script-side assignment to widget
keys, which crashed the run). ``INTERACTIVE_KEYS`` is retained purely as a
documentation registry of widget-bound keys; the sync mirrors only store keys
and never writes widget keys.
"""

# ---------------------------------------------------------------------------
# Session-state keys (C7): every bare-string key lives here, once.
# ---------------------------------------------------------------------------

# Fired once per session to avoid re-injecting the global CSS/JS script.

# Main chat-input widget — also in INTERACTIVE_KEYS.
MAIN_CHAT_INPUT_KEY: str = "main_chat_input"
# PDF nav input widget — also in INTERACTIVE_KEYS (v6 is the live generation).
PDF_NAV_INPUT_KEY: str = "pdf_nav_input_v6"
# One-shot page-jump token set by chat reference buttons.
PDF_TARGET_PAGE_KEY: str = "pdf_target_page"
# Timestamp of the user's last manual navigation (used to invalidate auto jumps).
MANUAL_NAV_TS_KEY: str = "manual_nav_ts"
# In-document search input inside the viewer fragment (components/viewer.py).
# Deliberately NOT in INTERACTIVE_KEYS: the sync mirrors store keys only and
# the search results live in the session store, guarded by file_hash.
PDF_SEARCH_INPUT_KEY: str = "pdf_doc_search_input"

# Keys bound to interactive widgets (uploaders, selectors, chat box, PDF nav)
# that must not be overwritten by the session-store sync during a rerun to
# prevent flicker (cursor jumping, input reset).
INTERACTIVE_KEYS: frozenset[str] = frozenset(
    {
        "pdf_uploader",
        "model_selector",
        "embedding_model_selector",
        "main_chat_input",
        PDF_NAV_INPUT_KEY,
    }
)


# Sidebar language selector widget (TASK 5 LANG toggle). Deliberately NOT in
# INTERACTIVE_KEYS: the sync mirrors store keys only, and the callback reads
# (never writes) this key, so it needs no flicker protection.
LANGUAGE_SELECTOR_KEY: str = "language_selector"

# Settings modal lifecycle (src/ui/components/sidebar.py). These are plain
# session-state flags, not widget keys. A dialog is a fragment, so settings
# callbacks only rerun the modal; dismissing it reruns the full app and lets
# main._handle_pending_tasks consume the store changes.
SETTINGS_DIALOG_OPEN_KEY: str = "settings_dialog_open"
CONFIRM_RESET_PENDING_KEY: str = "confirm_reset_pending"
# Bumped on every open/close so draft widget keys change and a cancelled or
# dismissed dialog cannot leak uncommitted values into the next opening.
SETTINGS_DRAFT_GENERATION_KEY: str = "settings_draft_generation"

# Runtime setting widgets inside the settings modal. Their values are written
# to common.runtime_settings by module-level callbacks in the sidebar.
VECTOR_CACHE_TOGGLE_KEY: str = "setting_vector_cache"
QUERY_CACHE_TOGGLE_KEY: str = "setting_query_cache"
GRADING_TOGGLE_KEY: str = "setting_grading"
RERANKER_ENGINE_SELECT_KEY: str = "setting_reranker_engine"
# Generation knobs owned by the settings modal (common.config RuntimeSettings).
TEMPERATURE_SLIDER_KEY: str = "setting_temperature"
MAX_TOKENS_SLIDER_KEY: str = "setting_max_tokens"
THINKING_TOGGLE_KEY: str = "setting_thinking"


def cancel_rebuild_key(sid: str, attempt: int | None = None) -> str:
    """Widget key for the RAG rebuild cancel button (components/chat.py)."""
    if attempt is None:
        return f"cancel_rebuild_{sid}"
    return f"cancel_rebuild_{sid}_{int(attempt)}"


def retry_build_key(sid: str, attempt: int | None = None) -> str:
    """Widget key for the RAG rebuild retry button (components/chat_build.py)."""
    if attempt is None:
        return f"retry_build_{sid}"
    return f"retry_build_{sid}_{int(attempt)}"


def reset_all_key(sid: str) -> str:
    """Return a session-scoped key for the Reset All button."""
    return f"reset_all_{sid}"


def doc_switch_key(sid: str, file_hash: str) -> str:
    """Widget key for a document-list switch button (components/doc_list.py)."""
    return f"doc_switch_{sid}_{file_hash[:16]}"


def doc_delete_key(sid: str, file_hash: str) -> str:
    """Widget key for a document-list delete button (components/doc_list.py)."""
    return f"doc_delete_{sid}_{file_hash[:16]}"


def doc_reindex_key(sid: str, file_hash: str) -> str:
    """Widget key for a document-list reindex button (components/doc_list.py)."""
    return f"doc_reindex_{sid}_{file_hash[:16]}"


def pdf_viewer_key(file_hash: str, page: int, annotations_sig: str = "") -> str:
    """Widget key for the PDF viewer component (components/viewer.py).

    페이지와 현재 페이지의 주석 시그니처를 키에 포함해 페이지 변경 또는
    동일 페이지 내 주석 갱신 시 컴포넌트가 재마운트되도록 한다
    (streamlit-pdf-viewer 0.0.30 프론트엔드는 prop 변경을 감시하지 않음).
    """
    if annotations_sig:
        return f"pdf_v8_{file_hash}_{page}_{annotations_sig}"
    return f"pdf_v8_{file_hash}_{page}"
