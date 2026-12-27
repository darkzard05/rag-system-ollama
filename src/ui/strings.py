"""Centralized UI string table with language switch support.

All user-facing strings are defined here instead of being scattered
across component modules.  Add a new language dict to ``UI_STRINGS``
to support additional locales.
"""

from __future__ import annotations

import ast
import sys
import types
from contextvars import ContextVar
from pathlib import Path

# ---------------------------------------------------------------------------
# Language switch
# ---------------------------------------------------------------------------

# Per-context language (round-6 interrogate pin): a module-global LANG
# bled across concurrent Streamlit sessions/threads — one session's
# set_lang overwrote another session's rendered strings mid-render.
_LANG_VAR: ContextVar[str] = ContextVar("ui_lang", default="en")


def set_lang(lang: str) -> None:
    """Switch the active UI language (current context only)."""
    _LANG_VAR.set(lang)


class _StringsModule(types.ModuleType):
    """Module shim: ``strings.LANG`` reads/writes route to the ContextVar."""

    @property
    def LANG(self) -> str:
        return _LANG_VAR.get()

    @LANG.setter
    def LANG(self, value: str) -> None:
        _LANG_VAR.set(value)

    @LANG.deleter
    def LANG(self) -> None:
        _LANG_VAR.set("en")


sys.modules[__name__].__class__ = _StringsModule


# ---------------------------------------------------------------------------
# Dropped-key tracking (WARNING counter — no silent OSError/UnicodeDecodeError drop)
# ---------------------------------------------------------------------------

_dropped_key_counter: int = 0


def dropped_key_count() -> int:
    """Return the number of times ``t(key`` was called with a missing key."""
    return _dropped_key_counter


def _record_dropped_key() -> None:
    """Increment the dropped-key WARNING counter."""
    global _dropped_key_counter
    _dropped_key_counter += 1


# ---------------------------------------------------------------------------
# String tables
# ---------------------------------------------------------------------------

UI_STRINGS: dict[str, dict[str, str]] = {
    "en": {
        # Phase labels (chat.py _PROCESS_PHASES)
        "phase_document_search": "Document Search",
        "phase_evidence_collection": "Evidence Collection",
        "phase_answer_generation": "Answer Generation",
        "phase_document_search_short": "Search",
        "phase_evidence_collection_short": "Evidence",
        "phase_answer_generation_short": "Generate",
        # Streaming status
        "status_stopped": "Generation stopped · No answer to display",
        # Captions
        "caption_stopped_partial": "Stopped · Partial answer preserved",
        # PDF viewer
        "pdf_error_data": "⚠️ Cannot load PDF data.",
        "pdf_error_open": (
            "⚠️ Cannot open PDF file. The file is corrupted or unsupported."
        ),
        "pdf_error_viewer": "PDF viewer error occurred. Please try again later.",
        "pdf_error_render": "PDF viewer rendering failed.",
        "pdf_highlight_load_failed": (
            "Cannot load highlights (coordinate cache read failed)."
        ),
        # Navigation (VIS-5: geometric ◀/▶ pair in both locales)
        "nav_prev": "◀ Previous",
        # PDF page input (viewer.py render_pdf_controls, collapsed label + inline total)
        "pdf_page_label": "Page",
        "pdf_page_count": "/ {total}",
        # Onboarding guide (chat_build._render_guidance_panel, single source)
        "onboarding_guide": (
            "Answers with cited evidence from your uploaded PDF.\n\n"
            "**How to start:**\n"
            "1. **Upload** a PDF document from the left sidebar.\n"
            "2. Once indexing finishes, freely ask anything about the document.\n"
            "3. Press a **citation button** in an AI answer to jump to that page."
        ),
        # Sidebar (sidebar.py, LANG toggle host — en values mirror the
        # pre-i18n literals so the default LANG="en" render is unchanged)
        # UX-2 label rules: labels are pure table language (domain terms
        # PDF/LLM/Ollama stay as-is); no emoji in action buttons
        # (status/info banners keep theirs); no hybrid "A / B" labels.
        "sidebar_upload_label": "Upload PDF Document",
        # UX-8: inline "?" help for core concepts (uploader/LLM/embedding roles).
        # While generating, the uploader is disabled and its help explains why
        # (the lock reason lives here instead of an inline sidebar caption).
        "sidebar_upload_help": (
            "The PDF is split into chunks and indexed as answer sources."
        ),
        "sidebar_upload_locked_generating_help": (
            "Uploading is locked while an answer is generated. It unlocks when "
            "the answer finishes or when you press \u25a0 Stop."
        ),
        # Document collection list (components/doc_list.py — multi-doc management)
        "doc_list_title": "Documents",
        "doc_switch": "Switch",
        "doc_delete": "Delete",
        "doc_reindex": "Reindex",
        "doc_reindex_help": (
            "Delete the cached index and rebuild it from the PDF. "
            "The conversation is kept."
        ),
        "doc_pending": "indexing",
        "doc_pages_fmt": "{n} pages",
        "doc_active_badge": "active",
        "sidebar_settings": "Settings",
        "sidebar_settings_help": (
            "Open the language, model, and session settings in a compact dialog."
        ),
        "sidebar_settings_locked_generating_help": (
            "Settings are locked while an answer is generated. Press \u25a0 Stop "
            "to change them now."
        ),
        "settings_intro": "Manage models and retrieval behavior in one place.",
        "settings_save": "Save",
        "settings_save_help": "Apply the changed settings and close the dialog.",
        "settings_cancel": "Cancel",
        "settings_cancel_help": "Close the dialog without saving changes.",
        "settings_group_model": "Model & language",
        "settings_group_behavior": "Retrieval & answers",
        "setting_vector_cache": "Reuse vector store cache",
        "setting_vector_cache_help": (
            "Load a cached FAISS index for an unchanged PDF instead of rebuilding it."
        ),
        "setting_query_cache": "Answer cache",
        "setting_query_cache_help": (
            "Reuse a previous answer when the same question is asked again."
        ),
        "setting_reranker_engine": "Reranker engine",
        "setting_reranker_engine_help": (
            "auto tries FlashRank first and falls back to semantic ranking."
        ),
        "setting_grading": "Document grading",
        "setting_grading_help": (
            "Check retrieved documents with the LLM before generating an answer."
        ),
        "setting_temperature": "Answer creativity (temperature)",
        "setting_temperature_help": (
            "Higher values make answers more varied; lower values keep them "
            "focused and repeatable."
        ),
        "setting_max_tokens": "Maximum answer length (tokens)",
        "setting_max_tokens_help": (
            "Upper bound on tokens generated per answer. Very low values can "
            "truncate answers and drop citations."
        ),
        "setting_thinking": "Model thinking",
        "setting_thinking_help": (
            "Let reasoning-capable models think before answering. Slower, but "
            "often more accurate on complex questions."
        ),
        "sidebar_llm_label": "LLM Model Selection",
        "sidebar_llm_help": (
            "The model that writes answers. Smaller models respond faster."
        ),
        # UX-7: LLM selector role badges (size parsed from the model ID)
        "model_badge_fast": "lightweight · fast",
        "model_badge_standard": "high-capability",
        "sidebar_ollama_hint": (
            "Start Ollama to select a model. "
            "[Installation guide](https://ollama.com/download)"
        ),
        "sidebar_refresh": "Refresh Models",
        "sidebar_refresh_help": "Refresh the list of models available in Ollama.",
        "sidebar_embedding_label": "Embedding Model Selection",
        "sidebar_embedding_help": (
            "The model that converts text into search vectors. "
            "Changing it rebuilds the index."
        ),
        "sidebar_new_chat": "New Chat",
        "sidebar_new_chat_help": "Start a new chat, keeping the uploaded documents.",
        "sidebar_reset": "Reset All",
        "sidebar_reset_help": "Delete all conversations and data.",
        "sidebar_reset_title": "Confirm Reset All",
        "sidebar_reset_body": (
            "This will delete all conversation history and uploaded document "
            "data. Do you want to continue?"
        ),
        "sidebar_cancel": "Cancel",
        "sidebar_confirm_reset": "Reset",
        "sidebar_switching": "⏳ Switching model... Please wait.",
        # INT-4: why the settings dialog controls are locked during generation
        "sidebar_locked_generating": (
            "Settings unlock when the answer finishes. "
            "Stop generation with the ■ button to change them sooner."
        ),
        "sidebar_language": "Language",
        "sidebar_language_help": "Switch the UI language.",
        "nav_next": "Next ▶",  # Ollama error
        # Expanders
        "expander_sources_reasoning": "Sources & Reasoning",
        "expander_sources_only": "Cited Sources",
        # Retry CTA (stopped-answer dead-end, mirrors build-error CTA shape)
        "action_retry_answer": "Retry answer",
        "action_retry_answer_help": "Ask the last question again",
        # Message export (chat._render_export_actions, completed answers)
        "export_markdown": "Markdown",
        "export_json": "JSON",
        "export_help": "Download this answer with its citations",
        # Regenerate (chat._render_regenerate_action, completed answers)
        "action_regenerate": "Regenerate",
        "action_regenerate_help": "Run this question again as a new answer",
        # Retry CTA (build-error dead-end, mirrors stopped-answer CTA shape)
        "action_retry_build": "Retry Analysis",
        "action_retry_build_help": "Rebuild the index from the uploaded PDF",
        "action_cancel_build": "Cancel Analysis",
        "expander_reasoning_only": "Thought Process",
        # Reference ghost skeleton (chat_references._render_references_content)
        "ref_ghost_searching": "🔍 searching p.{page} ▍",
        "ref_jump_help": "Go to PDF page {page}",
        "ref_section_title": "Reference",
        "ref_show_more": "Show {n} more references",
        # Streaming status fallbacks (chat._draw_streaming_message, streaming_core)
        "status_initial_search": "Analyzing the question and searching related knowledge... ▍",
        "status_short_active": "Working...",
        "status_fallback_generating": "Generating...",
        "status_fallback_stopping": "Stopping...",
        "status_citation_cleanup": "Tidying citations...",
        "status_citation_count": "Citations {n}",
        "error_prefix": "Error: ",
        # Document build progress (chat_build._render_build_progress_block)
        "doc_default_name": "Document",
        "cache_tag_reused": " (reusing previous analysis)",
        "cache_tag_new": " [new]",
        "build_cancelled": "Cancelling analysis...",
        "build_cancelled_status": "Analysis cancelled",
        "build_cancelled_by_user": "cancelled by the user",
        "build_cancelled_doc": "Document analysis cancelled.",
        "build_cancelled_async": "The background task was cancelled.",
        "build_error_generic": "An error occurred while analyzing the document. Check the file status and upload again.",
        "build_started_fmt": "Analysis started for '{file_name}'",
        "build_preparing_status": "Preparing analysis...",
        "build_error_doc_analysis": "Error during document analysis",
        "model_swap_switching": "Switching inference model...",
        "model_swap_switched": "Inference model switched",
        "model_swap_error": (
            "An error occurred while changing the answer generation model."
        ),
        "viewer_no_pdf": "No PDF to preview. Please upload a file from the sidebar.",
        # In-document navigation (components/viewer.py — TOC + search)
        "viewer_nav_label": "Browse",
        "viewer_toc_tab": "Contents",
        "viewer_search_tab": "Search",
        "viewer_toc_empty": "This document has no outline.",
        "viewer_toc_label": "Table of contents ({n})",
        "viewer_toc_jump_help": "Jump to this page",
        "viewer_toc_truncated": "Showing {shown} of {total} entries",
        "viewer_search_label": "Search in document",
        "viewer_search_placeholder": "Type a keyword, then press Search",
        "viewer_search_btn": "Search",
        "viewer_search_summary": '"{q}" — {hits} hits on {pages} pages',
        "viewer_search_empty": 'No matches for "{q}"',
        "viewer_search_hit": "Page {page} · {count} hits",
        "viewer_search_truncated": "Showing first {shown} of {total} pages",
        "stream_err_ollama": "Cannot reach the Ollama server. Check that it is running.",
        "stream_err_timeout": "Request timed out. The model may be overloaded — please try again.",
        "stream_err_concurrency": "Too many answers are being generated. Please try again in a moment.",
        "stream_err_stopped": "Generation was stopped by the user.",
        "stream_err_invalid_pdf": "The PDF file appears to be corrupted or in an unsupported format.",
        "stream_err_pdf": "A PDF processing error occurred. Please try re-uploading the file.",
        "stream_err_embedding": "The embedding model encountered an error. Please try again.",
        "stream_err_memory": "Insufficient memory to complete the operation. Try a smaller document.",
        "stream_err_generic": "An error occurred while generating the answer.",
        "build_analyzing": "Building knowledge base...",
        "build_in_progress": "Analyzing document",
        "build_phase_extracting": "Extracting text...",
        "build_phase_chunking": "Splitting into chunks...",
        "build_phase_indexing": "Building knowledge index...",
        "build_phase_registering": "Finalizing pipeline...",
        "build_phase_error": "Analysis failed",
        "build_error_no_text": (
            "This PDF has no extractable text. It looks like a scanned document "
            "— OCR is not supported yet. Please upload a text-based PDF."
        ),
        "build_error_dispatch": (
            "Document analysis could not be started. Please try again."
        ),
        "build_step_extract": "Extract",
        "build_step_chunk": "Chunk",
        "build_step_index": "Index",
        "build_step_finalize": "Finalize",
        "build_progress_caption": "{progress}% complete · {elapsed}s elapsed",
        "build_complete_caption": "Analysis took {elapsed}s",
        "build_complete_elapsed": "{elapsed}s",
        "build_complete_default": "Analysis complete",
        "build_complete_status": "Ready",
        # Chat input placeholders (chat._resolve_chat_input_state)
        "chat_placeholder_generating": "Generating an answer... (■ button on the right of the input to stop)",
        "chat_placeholder_swapping": "Switching the AI model... Please wait a moment.",
        "chat_placeholder_building": "Analyzing document knowledge... (you can ask once done)",
        # UX-5: no-file placeholder defers to the guidance panel (which already
        # gives the sidebar upload direction) instead of repeating it.
        "chat_placeholder_no_pdf": "Upload a PDF document to begin.",
        "chat_placeholder_not_ready": "Preparing the document index. Please wait a moment.",
        "chat_placeholder_build_failed": "Analysis failed or was cancelled. Retry the analysis or upload a new PDF.",
        "chat_placeholder_ready": "Ask anything about the document.",
        "chat_placeholder_next": "Type a follow-up question...",
        # Focus-order notice (chat.render_chat_input_area, WCAG 2.4.3 mitigation):
        # the input is DOM-first for streaming stability but visually last.
        "focus_order_notice": (
            "Note: the chat input comes first in keyboard tab order, "
            "but is shown at the bottom of the chat column."
        ),
    },
    "ko": {
        "phase_document_search": "문서 검색",
        "phase_evidence_collection": "증거 수집",
        "phase_answer_generation": "답변 생성",
        "phase_document_search_short": "검색",
        "phase_evidence_collection_short": "증거",
        "phase_answer_generation_short": "생성",
        "status_stopped": "답변 생성이 사용자에 의해 중단되었습니다.",
        "caption_stopped_partial": "정지됨 · 부분적인 답변 보존됨",
        "pdf_error_data": "⚠️ PDF 데이터를 불러올 수 없습니다.",
        "pdf_error_open": (
            "⚠️ PDF 파일을 열 수 없습니다. 파일이 손상되었거나 지원되지 않는 형식입니다."
        ),
        "pdf_error_viewer": "PDF 뷰어 오류가 발생했습니다. 잠시 후 다시 시도해주세요.",
        "pdf_error_render": "PDF 뷰어 렌더링에 실패했습니다.",
        "pdf_highlight_load_failed": (
            "본문 위치 정보를 불러오지 못해 하이라이트 표시를 건너뜁니다."
        ),
        "nav_prev": "◀ 이전",
        "pdf_page_label": "페이지",
        "pdf_page_count": "/ {total}",
        "onboarding_guide": (
            "업로드하신 PDF 문서의 내용을 바탕으로 정확한 근거와 함께 답변해 드립니다.\n\n"
            "**시작하는 방법:**\n"
            "1. **좌측 사이드바**에서 분석할 PDF 문서를 업로드해 주세요.\n"
            "2. 지식 베이스 구축이 완료되면 본문에 대한 질문을 자유롭게 입력하세요.\n"
            "3. AI 답변과 함께 제공되는 **인용 출처 버튼**을 누르면 해당 페이지로 즉시 이동합니다."
        ),
        "sidebar_upload_label": "PDF 문서 업로드",
        "sidebar_upload_help": (
            "PDF를 청크로 나누어 인덱싱하고 답변 근거로 사용합니다."
        ),
        "sidebar_upload_locked_generating_help": (
            "답변을 생성하는 동안에는 업로드할 수 없습니다. 생성이 끝나거나 "
            "■ 중지 버튼을 누르면 업로드할 수 있습니다."
        ),
        # 문서 컬렉션 목록 (components/doc_list.py — 멀티 문서 관리)
        "doc_list_title": "문서",
        "doc_switch": "전환",
        "doc_delete": "삭제",
        "doc_reindex": "재인덱스",
        "doc_reindex_help": (
            "캐시된 인덱스를 지우고 PDF에서 다시 만듭니다. 대화는 유지됩니다."
        ),
        "doc_pending": "인덱싱 중",
        "doc_pages_fmt": "{n}쪽",
        "doc_active_badge": "활성",
        "sidebar_settings": "설정",
        "sidebar_settings_help": (
            "언어·모델·세션 설정을 화면 중앙의 작은 창에서 엽니다."
        ),
        "sidebar_settings_locked_generating_help": (
            "생성 중에는 설정이 잠깁니다. ■ 중지 버튼을 누르면 지금 바로 바꿀 수 있습니다."
        ),
        "settings_intro": "모델과 검색 동작을 이곳에서 관리합니다.",
        "settings_save": "저장",
        "settings_save_help": "변경한 설정을 적용하고 창을 닫습니다.",
        "settings_cancel": "취소",
        "settings_cancel_help": "변경 사항을 저장하지 않고 창을 닫습니다.",
        "settings_group_model": "모델 및 언어",
        "settings_group_behavior": "검색 및 답변",
        "setting_vector_cache": "벡터스토어 캐시 재사용",
        "setting_vector_cache_help": (
            "동일 PDF의 인덱스를 캐시에서 불러와 재인덱싱을 건너뜁니다."
        ),
        "setting_query_cache": "답변 캐시",
        "setting_query_cache_help": (
            "같은 문서에 같은 질문을 다시 하면 이전 답변을 재사용합니다."
        ),
        "setting_reranker_engine": "리랭커 엔진",
        "setting_reranker_engine_help": (
            "auto는 FlashRank를 우선하고 실패 시 시맨틱 랭킹으로 폴백합니다."
        ),
        "setting_grading": "문서 채점",
        "setting_grading_help": (
            "답변 생성 전에 LLM으로 검색 문서의 관련성을 확인합니다."
        ),
        "setting_temperature": "답변 무작위성 (temperature)",
        "setting_temperature_help": (
            "높일수록 답변이 다양해지고, 낮출수록 일관되고 반복 가능해집니다."
        ),
        "setting_max_tokens": "최대 답변 길이 (토큰)",
        "setting_max_tokens_help": (
            "답변 한 번에 생성하는 토큰 상한입니다. 너무 낮으면 답변이 잘리고 "
            "인용이 누락될 수 있습니다."
        ),
        "setting_thinking": "모델 사고",
        "setting_thinking_help": (
            "추론 모델이 답변 전에 사고하도록 합니다. 느리지만 복잡한 질문에서 "
            "더 정확한 경우가 많습니다."
        ),
        "sidebar_llm_label": "LLM 모델 선택",
        "sidebar_llm_help": ("답변을 작성하는 모델입니다. 가벼울수록 빠릅니다."),
        # UX-7: LLM 셀렉터 역할 배지 (모델 ID에서 크기 파싱)
        "model_badge_fast": "경량 · 빠름",
        "model_badge_standard": "고성능",
        "sidebar_ollama_hint": (
            "모델을 선택하려면 Ollama를 시작하세요. "
            "[설치 안내](https://ollama.com/download)"
        ),
        "sidebar_refresh": "모델 새로고침",
        "sidebar_refresh_help": "Ollama에서 사용 가능한 모델 목록을 새로고침합니다.",
        "sidebar_embedding_label": "임베딩 모델 선택",
        "sidebar_embedding_help": (
            "텍스트를 검색 벡터로 바꾸는 모델입니다. 변경하면 인덱스를 다시 만듭니다."
        ),
        "sidebar_new_chat": "새 대화",
        "sidebar_new_chat_help": "업로드된 문서는 유지하고 새 대화를 시작합니다.",
        "sidebar_reset": "전체 초기화",
        "sidebar_reset_help": "모든 대화와 데이터를 삭제합니다.",
        "sidebar_reset_title": "전체 초기화 확인",
        "sidebar_reset_body": (
            "현재까지의 모든 대화 기록과 업로드된 문서 데이터가 삭제됩니다. "
            "계속하시겠습니까?"
        ),
        "sidebar_cancel": "취소",
        "sidebar_confirm_reset": "초기화 실행",
        "sidebar_switching": "⏳ 모델 전환 중입니다. 잠시만 기다려 주세요.",
        "sidebar_locked_generating": (
            "답변이 끝나면 설정을 바꿀 수 있습니다. "
            "■ 버튼으로 생성을 멈추면 바로 바꿀 수 있습니다."
        ),
        "sidebar_language": "언어",
        "sidebar_language_help": "UI 언어를 전환합니다.",
        "nav_next": "다음 ▶",
        # Expanders
        "expander_sources_reasoning": "출처 및 추론 과정",
        "expander_sources_only": "인용 출처",
        "action_retry_answer": "다시 답변 생성",
        "action_retry_answer_help": "마지막 질문을 다시 요청합니다",
        # Message export (chat._render_export_actions, completed answers)
        "export_markdown": "마크다운",
        "export_json": "JSON",
        "export_help": "이 답변과 인용을 다운로드합니다",
        # Regenerate (chat._render_regenerate_action, completed answers)
        "action_regenerate": "다시 생성",
        "action_regenerate_help": "이 질문으로 새 답변을 생성합니다",
        "action_retry_build": "다시 시도",
        "action_retry_build_help": "업로드한 PDF로 인덱스를 다시 만듭니다",
        "action_cancel_build": "분석 취소",
        "expander_reasoning_only": "사고 과정",
        # Reference ghost skeleton (chat_references._render_references_content)
        "ref_ghost_searching": "🔍 p.{page} 검색 중 ▍",
        "ref_jump_help": "PDF {page}페이지로 이동",
        "ref_section_title": "Reference",
        "ref_show_more": "인용 {n}개 더 보기",
        # Streaming status fallbacks (chat._draw_streaming_message, streaming_core)
        "status_initial_search": "질문을 분석하고 관련 지식을 검색하는 중입니다... ▍",
        "status_short_active": "진행 중...",
        "status_fallback_generating": "생성 중...",
        "status_fallback_stopping": "중지 중...",
        "status_citation_cleanup": "인용 정리 중...",
        "status_citation_count": "인용 {n}개",
        "error_prefix": "오류: ",
        # Document build progress (chat_build._render_build_progress_block)
        "doc_default_name": "문서",
        "cache_tag_reused": " (기존 분석 재사용)",
        "cache_tag_new": " [new]",
        "build_cancelled": "분석 취소 중...",
        "build_cancelled_status": "분석 취소됨",
        "build_cancelled_by_user": "사용자가 취소함",
        "build_cancelled_doc": "문서 분석이 취소되었습니다.",
        "build_cancelled_async": "백그라운드 작업이 취소되었습니다.",
        "build_error_generic": "문서 분석 중 오류가 발생했습니다. 파일 상태를 확인하신 후 다시 업로드해 주세요.",
        "build_started_fmt": "'{file_name}' 문서 분석을 시작했습니다.",
        "build_preparing_status": "분석 준비 중...",
        "build_error_doc_analysis": "문서 분석 중 오류가 발생했습니다.",
        "model_swap_switching": "추론 모델을 전환하는 중...",
        "model_swap_switched": "추론 모델이 전환되었습니다.",
        "model_swap_error": "답변 생성 모델을 변경하는 중 오류가 발생했습니다.",
        "viewer_no_pdf": "미리볼 PDF가 없습니다. 사이드바에서 파일을 업로드해 주세요.",
        # 문서 내 내비게이션 (components/viewer.py — 목차 + 검색)
        "viewer_nav_label": "탐색",
        "viewer_toc_tab": "목차",
        "viewer_search_tab": "검색",
        "viewer_toc_empty": "이 문서에는 목차가 없습니다.",
        "viewer_toc_label": "목차 ({n})",
        "viewer_toc_jump_help": "이 페이지로 이동합니다",
        "viewer_toc_truncated": "{total}개 항목 중 {shown}개 표시",
        "viewer_search_label": "문서 내 검색",
        "viewer_search_placeholder": "키워드를 입력하고 검색을 눌러 주세요",
        "viewer_search_btn": "검색",
        "viewer_search_summary": '"{q}" — {pages} 페이지에서 {hits}건',
        "viewer_search_empty": '"{q}" 검색 결과가 없습니다',
        "viewer_search_hit": "{page} 페이지 · {count}건",
        "viewer_search_truncated": "{total} 페이지 중 처음 {shown} 페이지 표시",
        "stream_err_ollama": "Ollama 서버에 연결할 수 없습니다. 서버가 실행 중인지 확인해 주세요.",
        "stream_err_timeout": "요청 시간이 초과되었습니다. 모델이 과부하 중일 수 있습니다 — 잠시 후 다시 시도해 주세요.",
        "stream_err_concurrency": "동시 응답 생성 한도에 도달했습니다. 잠시 후 다시 시도해 주세요.",
        "stream_err_stopped": "사용자가 생성을 중지했습니다.",
        "stream_err_invalid_pdf": "PDF 파일이 손상되었거나 지원되지 않는 형식입니다.",
        "stream_err_pdf": "PDF 처리 중 오류가 발생했습니다. 파일을 다시 업로드해 주세요.",
        "stream_err_embedding": "임베딩 모델에서 오류가 발생했습니다. 다시 시도해 주세요.",
        "stream_err_memory": "작업 완료에 메모리가 부족합니다. 더 작은 문서를 시도해 주세요.",
        "stream_err_generic": "응답 생성 중 오류가 발생했습니다.",
        "build_analyzing": "지식 베이스 구축 중...",
        "build_in_progress": "문서 분석 중",
        "build_phase_extracting": "텍스트 추출 중...",
        "build_phase_chunking": "청크 분할 중...",
        "build_phase_indexing": "지식 인덱스 구축 중...",
        "build_phase_registering": "파이프라인 마무리 중...",
        "build_phase_error": "분석 실패",
        "build_error_no_text": (
            "이 PDF에는 추출 가능한 텍스트가 없습니다. 스캔(이미지) PDF는 아직 "
            "지원하지 않습니다. 텍스트 기반 PDF를 업로드해 주세요."
        ),
        "build_error_dispatch": "문서 분석을 시작할 수 없습니다. 다시 시도해 주세요.",
        "build_step_extract": "추출",
        "build_step_chunk": "청킹",
        "build_step_index": "인덱싱",
        "build_step_finalize": "마무리",
        "build_progress_caption": "{progress}% 완료 · {elapsed}초 경과",
        "build_complete_caption": "분석 소요 시간: {elapsed}초",
        "build_complete_elapsed": "{elapsed}초",
        "build_complete_default": "분석 완료",
        "build_complete_status": "준비 완료",
        # Chat input placeholders (chat._resolve_chat_input_state)
        "chat_placeholder_generating": "답변을 생성하고 있습니다... (중지는 입력창 우측 ■ 버튼)",
        "chat_placeholder_swapping": "AI 모델을 전환하는 중입니다... 잠시만 기다려 주세요.",
        "chat_placeholder_building": "문서 지식을 분석하고 있습니다... (완료 후 질문 가능)",
        "chat_placeholder_no_pdf": "PDF 문서를 업로드하면 시작할 수 있습니다.",
        "chat_placeholder_not_ready": "문서 인덱스를 준비 중입니다. 잠시만 기다려 주세요.",
        "chat_placeholder_build_failed": "분석에 실패하거나 취소했습니다. 분석을 다시 시도하거나 새 PDF를 업로드해 주세요.",
        "chat_placeholder_ready": "문서 내용에 대해 궁금한 점을 질문해 보세요.",
        "chat_placeholder_next": "이어서 추가 질문을 입력하세요...",
        # 포커스 순서 고지 (chat.render_chat_input_area, WCAG 2.4.3 완화책):
        # 입력창은 스트리밍 안정성을 위해 DOM상 먼저 두지만 시각적으로는 하단 고정.
        "focus_order_notice": (
            "안내: 채팅 입력창은 키보드 탭 순서상 먼저 나오지만, "
            "화면에서는 채팅 열 하단에 표시됩니다."
        ),
    },
}


def t(key: str) -> str:
    """Look up a UI string by key for the active language.

    If the key is not found in the active language table, a WARNING is
    recorded via ``_record_dropped_key()`` (no silent OSError/UnicodeDecodeError
    drop — the key is still returned as fallback so rendering is not broken,
    but the caller can check ``dropped_key_count()``).
    """
    result = UI_STRINGS.get(_LANG_VAR.get(), UI_STRINGS["en"]).get(key, None)
    if result is None:
        _record_dropped_key()
        return key
    return result


# ---------------------------------------------------------------------------
# AST‑based key collection (both‑direction i18n gate)
# ---------------------------------------------------------------------------

_DirectKeySet = set[str]


def _collect_t_keys_ast(root: Path) -> _DirectKeySet:
    """Scan Python source under *root* for literal ``t("key")`` calls.

    Only ``ast.parse`` literal calls are counted — comments and string
    concatenation are excluded (comment‑spoof proof).
    """
    found: _DirectKeySet = set()
    for path in root.rglob("*.py"):
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            text = ""
        if not text:
            continue
        try:
            tree = ast.parse(text, filename=str(path))
        except SyntaxError:
            tree = ast.Module(body=[], type_ignores=[])
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "t"
            ):
                # Collect only literal string arguments; skip non-literal args
                for arg in node.args:
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                        found.add(arg.value)
    return found


# Build-phase detail keys resolved dynamically via
# ``core.build_state.PHASE_DETAIL_KEY`` (``t(detail_key)`` with a variable, so
# the AST literal gate cannot see them — registered here as indirect keys,
# mirroring the ``PHASE_KEYWORDS`` pattern).
BUILD_PHASE_KEYS: tuple[str, ...] = (
    "build_in_progress",
    "build_phase_extracting",
    "build_phase_chunking",
    "build_phase_indexing",
    "build_phase_registering",
    "build_phase_error",
)


def _indirect_keys() -> set[str]:
    """Keys consumed via ``PHASE_KEYWORDS`` (resolved dynamically in ``t``)."""
    return {key for key, _keywords in PHASE_KEYWORDS} | set(BUILD_PHASE_KEYS)


def gate_en_keys_read() -> tuple[set[str], set[str]]:
    """i18n gate: every ``en`` key must be read directly or via ``PHASE_KEYWORDS``.

    Returns
        missing: keys in ``UI_STRINGS["en"]`` not found in any ``t()`` call or
                 ``PHASE_KEYWORDS``
        absent_phase: ``PHASE_KEYWORDS`` keys missing from ``UI_STRINGS["en"]``
    """
    root = Path(__file__).resolve().parents[2] / "src"
    direct_found = _collect_t_keys_ast(root)
    indirect = _indirect_keys()
    readable = direct_found | indirect
    missing = set(UI_STRINGS["en"]) - readable
    absent_phase = indirect - set(UI_STRINGS["en"])
    return missing, absent_phase


def gate_tables_symmetric() -> bool:
    """i18n gate: the ``en`` and ``ko`` tables must carry the same key set."""
    return set(UI_STRINGS["en"]) == set(UI_STRINGS["ko"])


# ---------------------------------------------------------------------------
# Phase keywords (used for status-text matching, language-independent)
# ---------------------------------------------------------------------------

PHASE_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "phase_document_search",
        ("검색", "fetch", "retriev", "search", "찾았"),
    ),
    (
        "phase_evidence_collection",
        ("증거", "연결", "context", "evidence", "리랭크", "rerank", "검증"),
    ),
    (
        "phase_answer_generation",
        ("답변", "생성", "generate", "response", "작성", "인용", "citation"),
    ),
)


def get_phase_labels() -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Return phase labels resolved for the active language."""
    return tuple((t(key), keywords) for key, keywords in PHASE_KEYWORDS)


def get_short_phase_labels() -> tuple[str, ...]:
    """Return compact phase labels in PHASE_KEYWORDS order."""
    labels = {
        "phase_document_search": t("phase_document_search_short"),
        "phase_evidence_collection": t("phase_evidence_collection_short"),
        "phase_answer_generation": t("phase_answer_generation_short"),
    }
    return tuple(labels[key] for key, _keywords in PHASE_KEYWORDS)
