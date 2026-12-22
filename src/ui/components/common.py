"""Shared UI helpers for the RAG Streamlit frontend.

Centralizes cross-component UI idioms that were previously re-implemented
(verbatim) in multiple component files, so chat / viewer / streaming stop
drifting apart. Covers:

- ``AVATARS`` / ``role_avatar`` — canonical chat-message avatars (D3)
- ``get_doc_metadata`` — document metadata extraction (D2, 3x dup)
- ``status_line`` — middot-joined status fragments (D6/D7/C3)
- ``ui_error`` / ``show_pdf_error`` — unified, friendly-only error exposure (C1/D1)
- ``navigate_to_page`` — single page-jump helper (D4, manager-only)
"""

from __future__ import annotations

import contextlib
import html
import re
import time
from typing import Any

import streamlit as st
from streamlit.errors import StreamlitAPIException

from common.utils import (
    normalize_latex_delimiters,
    strict_page_int,
    strip_context_tokens,
)
from core.session import SessionManager
from ui.strings import t
from ui.widget_keys import PDF_NAV_INPUT_KEY

# ---------------------------------------------------------------------------
# Avatars (D3): single source of truth across chat.py / viewer.py
# ---------------------------------------------------------------------------

AVATARS: dict[str, str] = {
    "assistant": "🤖",
    "user": "👤",
    "error": "❌",
}


def role_avatar(role: str) -> str:
    """Return the canonical avatar emoji for a chat role."""
    return AVATARS.get(role, "👤")


def retry_actions(message: str, cta: str, retry_kind: str) -> dict[str, Any]:
    """Build the retry-action payload shared by build and answer retries."""
    return {
        "message": message,
        "cause": message,
        "retryable": True,
        "retry_kind": retry_kind,
        "cta": [cta],
    }


def resolve_pdf_annotations(sid: str, file_hash: str | None) -> list[dict[str, Any]]:
    """Read annotations for one PDF file, keeping legacy list payloads valid."""
    raw = SessionManager.get("pdf_annotations", [], session_id=sid)
    if isinstance(raw, dict):
        annotations = (
            raw.get("annotations", []) if raw.get("file_hash") == file_hash else []
        )
    else:
        annotations = raw
    return annotations if isinstance(annotations, list) else []


# ---------------------------------------------------------------------------
# Document metadata extraction (D2): was duplicated 3x in chat/streaming
# ---------------------------------------------------------------------------


def get_doc_metadata(doc: object) -> dict:
    """Extract the ``metadata`` mapping from a document-like object.

    Handles both attribute-style (LangChain ``Document``) and
    mapping-style payloads. Returns ``{}`` when nothing usable is found.
    """
    if hasattr(doc, "metadata"):
        meta = doc.metadata
        return meta if isinstance(meta, dict) else {}
    if isinstance(doc, dict):
        meta = doc.get("metadata")
        return meta if isinstance(meta, dict) else {}
    return {}


# ---------------------------------------------------------------------------
# Status fragment joiner (D6/D7/C3)
# ---------------------------------------------------------------------------


def doc_page_text(doc: object) -> str:
    """Document 객체/dict 양식을 모두 지원하는 본문 추출."""
    content = getattr(doc, "page_content", None)
    if content is None and isinstance(doc, dict):
        content = doc.get("page_content")
    return content if isinstance(content, str) else ""


def status_line(*parts: str) -> str:
    """Join non-empty status fragments with a middot.

    Used for "Answer complete · N references", "{file} · Ready",
    "Time · Retrieved · Model", etc. Empty fragments are skipped so callers
    don't need to guard every piece.
    """
    return " · ".join(p for p in parts if p)


# ---------------------------------------------------------------------------
# Error exposure (C1/D1): unified, friendly-only
# ---------------------------------------------------------------------------


def ui_error(message: str) -> None:
    """Render a user-facing error through one consistent path.

    Never pass raw exception text here — surface a friendly constant instead.
    Centralizing the call keeps error phrasing/exposure policy in one place.
    """
    st.error(message)


def show_pdf_error(kind: str = "open") -> None:
    """Render the canonical PDF error message (D1).

    kind="open" -> file cannot be opened (corrupt / unsupported).
    kind="data" -> PDF bytes could not be loaded.
    """
    if kind == "data":
        st.error(t("pdf_error_data"))
        return
    st.error(t("pdf_error_open"))


# ---------------------------------------------------------------------------
# Navigation (D4): single page-jump helper shared by viewer callbacks
# ---------------------------------------------------------------------------


def normalize_text_for_dedup(text: object) -> str:
    """Branch-D dedup 본문 정규화: 연속 공백 축소 + 소문자화 (단일 진원)."""
    if not isinstance(text, str):
        return ""
    return re.sub(r"\s+", " ", text).strip().lower()


def as_list(value: object) -> list[Any]:
    """List/tuple payloads pass through as a list; anything else is empty.

    One boundary normalization for documents/citations payloads so a
    malformed scalar (``citations=1``, ``documents="x"`` from a corrupt
    persisted message) degrades to no rows instead of crashing iteration
    at every consumer.
    """
    return list(value) if isinstance(value, (list, tuple)) else []


def as_dict(value: object) -> dict[Any, Any]:
    """Dict payloads pass through; anything else (corrupt ``metrics=5``/``"x"``)
    degrades to an empty dict instead of crashing ``.get`` at every consumer.

    Mirror of :func:`as_list` for the metrics boundary.
    """
    return value if isinstance(value, dict) else {}


def as_text(value: object) -> str:
    """Str payloads pass through; anything else (corrupt ``content=5``) degrades
    to empty string instead of crashing ``.replace``/``.strip`` downstream.

    Mirror of :func:`as_list` for the text boundary.
    """
    return value if isinstance(value, str) else ""


def coerce_page(value: object) -> int | None:
    """메타데이터/인용/점프 토큰의 페이지 값을 1 이상 정수로 정규화한다.

    Thin UI-facing alias for ``common.utils.strict_page_int`` — the single
    page parser for the whole repo. Bools, non-integers, and unparseable
    strings are ``None`` so callers fall back explicitly instead of
    truncating or crashing on ``int()``. Do not re-implement the parse
    here: the previous UI-local copy drifted from the highlight/memo
    copies (unbounded raw-int branch, float-routed strings accepting
    ``"1e3"``/``"1_0"``), and ``tests/unit/test_page_coercion_gate.py``
    rejects a second parser outside ``common.utils``.
    """
    return strict_page_int(value)


def navigate_to_page(page: int) -> None:
    """Single page-jump path: SessionManager keys only (shared by viewer nav).

    Writes ``current_page`` (clamped to >= 1; the upper bound is clamped by
    callers holding the cached total) and ``manual_nav_ts``. Also syncs the
    widget-bound nav input key (``PDF_NAV_INPUT_KEY``) so the viewer Page
    ``number_input`` displays the jumped page instead of staying stale: this
    write happens in callback phase (before the next script run instantiates
    the widget), which is the sanctioned Streamlit pattern — the bridge sync
    mirrors store keys only and never overwrites widget keys. Never calls
    ``st.rerun`` (Task2) — the nav input widget receives its default from the
    manager at render time (``value=current_page`` in ``render_pdf_controls``).
    """
    target = max(1, page)
    SessionManager.set("current_page", target)
    SessionManager.set("manual_nav_ts", time.time())
    with contextlib.suppress(AttributeError, RuntimeError, StreamlitAPIException):
        st.session_state[PDF_NAV_INPUT_KEY] = target


def format_chat_display_text(content: str, is_assistant: bool = True) -> str:
    """채팅 말풍선에 렌더링할 텍스트를 안전하고 일관된 형식으로 전처리합니다."""
    if not content:
        return ""
    display_text = html.escape(content) if is_assistant else content
    display_text = normalize_latex_delimiters(display_text)
    if is_assistant:
        display_text = strip_context_tokens(display_text)
    return display_text
