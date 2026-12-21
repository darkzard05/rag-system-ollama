"""
PDF 뷰어 및 문서 관련 UI 컴포넌트.
@st.fragment를 사용하여 PDF 렌더링과 네비게이션이 전체 페이지 리런 없이 독립적으로 업데이트됩니다.
"""

import json
import logging
import math
import os
import sys
import time
from typing import Any

import streamlit as st

from common.exceptions import PDFProcessingError
from common.pdf_utils import get_pdf_page_count, open_pdf_document
from common.utils import fast_hash, finite_coord_value, safe_cache_data
from core.session import SessionManager
from ui.components.common import (
    coerce_page,
    get_doc_metadata,
    navigate_to_page,
    resolve_pdf_annotations,
    show_pdf_error,
    ui_error,
)
from ui.strings import t
from ui.widget_keys import (
    MANUAL_NAV_TS_KEY,
    PDF_NAV_INPUT_KEY,
    PDF_SEARCH_INPUT_KEY,
    PDF_TARGET_PAGE_KEY,
    pdf_viewer_key,
)

logger = logging.getLogger(__name__)

_TOKEN_ABSENT = object()
_PDF_VIEWER_WARMED = False
# ``declare_component`` registers under f"{module_name}.{name}" where the
# module is ``streamlit_pdf_viewer`` and the declared name is the same.
_PDF_VIEWER_COMPONENT_NAME = "streamlit_pdf_viewer.streamlit_pdf_viewer"


def _pdf_viewer_component_registered() -> bool:
    """Whether the runtime registry already holds the pdf viewer component."""
    from streamlit.components.v1.component_registry import ComponentRegistry

    registry = ComponentRegistry.instance()
    return registry.get_component(_PDF_VIEWER_COMPONENT_NAME) is not None


def _pdf_viewer_registered_lenient() -> bool:
    """Registered check where an unavailable registry counts as unregistered.

    ``ComponentRegistry.instance()`` raises when no Runtime exists yet, but
    that must not abort the warmup before the import is even attempted:
    treat the lookup failure as "not registered" and fall through.
    """
    try:
        return _pdf_viewer_component_registered()
    except Exception:
        return False


def _warm_pdf_viewer_component() -> None:
    """Register ``streamlit_pdf_viewer`` on the script thread, once.

    Called at the top of ``render_pdf_area()`` so the one-time import cost
    is paid on the first (empty-state) render at boot instead of in the
    upload frame. Must stay on the script thread: ``declare_component``
    needs a ScriptRunContext, which background threads lack. Without one
    the registration is skipped while the module stays cached in
    ``sys.modules``, which poisons every later import (viewer 404) — so
    bail out before importing and leave the flag unset for a later retry.

    The flag latches only once the registry confirms the component is
    registered, and a latched flag is re-checked on every call: a runtime
    replaced under a latched flag (fresh empty registry) falls through to
    the heal path instead of trusting the stale latch forever.
    """
    global _PDF_VIEWER_WARMED
    if _PDF_VIEWER_WARMED:
        try:
            if _pdf_viewer_component_registered():
                return
        except Exception:
            return
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        if get_script_run_ctx(suppress_warning=True) is None:
            return
        for _attempt in range(2):
            cached_module = sys.modules.get("streamlit_pdf_viewer")
            if (
                cached_module is not None
                and hasattr(cached_module, "pdf_viewer")
                and not _pdf_viewer_registered_lenient()
            ):
                # A ctx-less import already cached the completed module
                # without ever registering it; ``__import__`` would return
                # the cached copy and ``declare_component`` would never
                # re-run. Evict the poisoned entries so the import below
                # re-executes the module on this script thread and
                # registers for real. A module still being imported by
                # another thread has no ``pdf_viewer`` yet — never evict
                # those: deleting a loading module breaks the other
                # thread's import and executes the module twice. The
                # ``__import__`` below waits on the import lock instead,
                # and the post-import registration check decides.
                for mod_name in [
                    name
                    for name in sys.modules
                    if name == "streamlit_pdf_viewer"
                    or name.startswith("streamlit_pdf_viewer.")
                ]:
                    del sys.modules[mod_name]
            __import__("streamlit_pdf_viewer")
            if _pdf_viewer_component_registered():
                break
        else:
            logger.warning(
                "[PDF] streamlit_pdf_viewer warmup did not register the "
                "component; will retry on a later render"
            )
            return
    except Exception as exc:
        logger.warning(f"[PDF] streamlit_pdf_viewer warmup skipped: {exc}")
        return
    _PDF_VIEWER_WARMED = True


def _load_pdf_viewer_component() -> Any:
    """Return a registered component or fail before any render-side import.

    Actual rendering must use this accessor too: calling it only from the
    empty-state area leaves a direct render free to reuse a poisoned cache.
    The registration check is deliberately fail-closed; otherwise a missing
    context or failed warmup would be followed by the same ctx-less import
    that this lifecycle exists to prevent.
    """
    _warm_pdf_viewer_component()
    if not _pdf_viewer_registered_lenient():
        raise PDFProcessingError("PDF viewer component is not registered")
    from streamlit_pdf_viewer import pdf_viewer

    return pdf_viewer


def _safe_ts(value: object) -> float:
    """Parse a session timestamp defensively (malformed/non-finite -> 0.0)."""
    try:
        parsed = float(value or 0)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        return 0.0
    return parsed if math.isfinite(parsed) else 0.0


def _render_coord_cache_warnings() -> None:
    """좌표 캐시 읽기 실패 문서마다 per-source 경고를 출력합니다.

    coord_cache_error 마커는 document_hydrator가 실패한 파일 단위로 설정하며,
    스트리밍이 어시스턴트 턴에 영속한 documents에서 감지해 사용자에게
    '하이라이트를 불러올 수 없습니다'를 명시적으로 보여준다. 다른 소스
    렌더링을 막지 않는다. (세션 키 ``documents``에는 생산자가 없다.)
    """
    messages = SessionManager.get_messages() or []
    documents: list = []
    for msg in reversed(messages):
        # Latest completed assistant turn is the source of truth; a
        # streaming placeholder (documents=[]) must not mask the last
        # completed turn's failure, and an older turn's failure must not
        # outlive a newer completed turn that needed no coords.
        if (
            isinstance(msg, dict)
            and msg.get("role") == "assistant"
            and msg.get("msg_type") == "general"
        ):
            documents = msg.get("documents") or []
            break
    if not documents:
        return
    failed = 0
    seen_sources: set[str] = set()
    for doc in documents:
        meta = get_doc_metadata(doc)
        if not meta.get("coord_cache_error"):
            continue
        source = meta.get("file_path") or meta.get("source") or "문서"
        if source in seen_sources:
            continue
        seen_sources.add(source)
        failed += 1
    if failed:
        st.warning(t("pdf_highlight_load_failed"))


def _get_pending_upload_bytes(
    session_id: str, expected_file_hash: str | None = None
) -> bytes | None:
    """디스크 플러시 전 세션 SSoT(``pending_upload_persist``)에서 업로드 바이트를 조회한다.

    Streamlit 런타임은 ``src/main.py`` 를 ``sys.modules["__main__"]`` / ``"main"`` 에
    등록하지 않으므로 모듈 탐색 대신 ``SessionManager`` 를 직접 읽는다.
    세션 저장소에 없을 때만 기존 테스트 목 호환을 위해 ``sys.modules`` 폴백을 수행한다.
    """
    pending = SessionManager.get("pending_upload_persist", None, session_id)
    if isinstance(pending, dict):
        pending_hash = pending.get("file_hash")
        # Fail closed (round-5 interrogate pin): an unlabeled pending
        # record (missing/None hash) must not serve its bytes under an
        # expected hash belonging to a different document.
        if expected_file_hash and str(pending_hash or "") != expected_file_hash:
            return None
        data = pending.get("file_bytes")
        return data if isinstance(data, bytes) and data else None

    import sys

    for mod_name in ("__main__", "src.main", "main"):
        module = sys.modules.get(mod_name)
        getter = getattr(module, "get_pending_upload_bytes", None)
        if callable(getter):
            try:
                value = getter(session_id)
            except Exception:
                return None
            return value if isinstance(value, bytes) and value else None
    return None


def _extract_page_bytes(doc, page: int) -> bytes:
    """열려 있는 문서에서 단일 페이지를 고속 직렬화한다 (1-based page)."""
    import pymupdf as fitz

    if doc.page_count == 0 or page > doc.page_count:
        return b""
    new_doc = fitz.open()
    try:
        new_doc.insert_pdf(doc, from_page=page - 1, to_page=page - 1)
        # deflate=False로 불필요한 zlib 압축 CPU 소모 제거 (단일 페이지 고속 직렬화)
        return new_doc.tobytes(garbage=0, deflate=False)
    finally:
        new_doc.close()


@safe_cache_data(ttl=300, show_spinner=False)
def _read_pdf_bytes_cached(pdf_path: str, mtime_ns: int) -> bytes:
    """실제 파일이 존재하고 비어 있지 않을 때만 캐시되는 PDF 전체 바이트 리더.

    mtime_ns 를 키에 포함해 파일이 원자적으로 교체되면 새 엔트리로 읽는다.
    빈 결과는 예외로 승격해 ``st.cache_data`` 에 b"" 가 고정되지 않게 한다.
    """
    with open(pdf_path, "rb") as f:
        data = f.read()
    if not data:
        raise OSError(f"empty PDF file: {pdf_path}")
    return data


@safe_cache_data(ttl=300, show_spinner=False)
def _read_pdf_total_pages_cached(pdf_path: str, mtime_ns: int) -> int | None:
    """유효한 페이지 수만 캐시한다 (None/0 은 예외로 승격)."""
    pages = get_pdf_page_count(pdf_path)
    if not pages:
        raise ValueError(f"unreadable PDF: {pdf_path}")
    return pages


@safe_cache_data(ttl=300, show_spinner=False)
def _read_pdf_toc_cached(pdf_path: str, mtime_ns: int) -> list[list]:
    """문서 아웃라인(목차)을 읽는다. 아웃라인 없는 문서는 빈 리스트(유효 결과)."""
    with open_pdf_document(pdf_path) as doc:
        return [list(row[:3]) for row in doc.get_toc(simple=True)]


@safe_cache_data(ttl=300, show_spinner=False)
def _search_pdf_query_cached(pdf_path: str, mtime_ns: int, query: str) -> list[list]:
    """전 페이지에서 query의 발생 페이지/횟수를 모은다: [[page, count], ...]."""
    results: list[list] = []
    with open_pdf_document(pdf_path) as doc:
        for index in range(doc.page_count):
            page = doc.load_page(index)
            hits = page.search_for(query)
            if hits:
                results.append([index + 1, len(hits)])
    return results


def _parse_toc_row(row: object) -> tuple[int, str, int] | None:
    """목차 행을 (level, title, page)로 정규화한다. 형식 오류 행은 None."""
    if not isinstance(row, (list, tuple)) or len(row) < 3:
        return None
    try:
        level, title, page = int(row[0]), str(row[1]).strip(), int(row[2])
    except (TypeError, ValueError):
        return None
    if page > 0 and title:
        return (max(1, level), title, page)
    return None


def _parse_search_row(row: object) -> tuple[int, int] | None:
    """검색 결과 행을 (page, hit_count)로 정규화한다. 형식 오류 행은 None."""
    if not isinstance(row, (list, tuple)) or len(row) < 2:
        return None
    try:
        return (int(row[0]), int(row[1]))
    except (TypeError, ValueError):
        return None


def _get_pdf_toc(pdf_path: str) -> list[tuple[int, str, int]]:
    """목차 엔트리 (level, title, page) 목록. 파일 없거나 실패 시 빈 목록."""
    if not pdf_path:
        return []
    try:
        stat = os.stat(pdf_path)
    except OSError:
        return []
    if stat.st_size <= 0:
        return []
    try:
        raw = _read_pdf_toc_cached(pdf_path, stat.st_mtime_ns)
    except (OSError, PDFProcessingError) as e:
        logger.error(f"PDF 목차 조회 실패 ({pdf_path}): {e}")
        return []
    entries: list[tuple[int, str, int]] = []
    for row in raw:
        parsed = _parse_toc_row(row)
        if parsed is not None:
            entries.append(parsed)
    return entries


def _search_pdf_query(pdf_path: str, query: str) -> list[tuple[int, int]]:
    """문서 내 검색: (page, hit_count) 목록. 실패 시 빈 목록 (절대 raise 안 함)."""
    query = query.strip()
    if not pdf_path or not query:
        return []
    try:
        stat = os.stat(pdf_path)
    except OSError:
        return []
    if stat.st_size <= 0:
        return []
    try:
        raw = _search_pdf_query_cached(pdf_path, stat.st_mtime_ns, query)
    except (OSError, PDFProcessingError) as e:
        logger.error(f"PDF 검색 실패 ({pdf_path}): {e}")
        return []
    results: list[tuple[int, int]] = []
    for row in raw:
        parsed = _parse_search_row(row)
        if parsed is not None:
            results.append(parsed)
    return results


@safe_cache_data(ttl=300, show_spinner=False)
def _read_pdf_page_bytes_cached(
    pdf_path: str, file_hash: str, page: int, mtime_ns: int
) -> bytes:
    """단일 페이지 추출 결과 중 비어 있지 않은 값만 캐시한다."""
    _ = file_hash  # 캐시 키 일부(파일 교체/해시별 분리)로만 사용
    with open_pdf_document(pdf_path) as doc:
        data = _extract_page_bytes(doc, page)
    if not data:
        raise ValueError(f"page {page} extraction returned empty: {pdf_path}")
    return data


def _get_pdf_bytes(pdf_path: str) -> bytes:
    """PDF 전체 바이트를 반환한다 (파일 미존재/읽기 실패 시 b"").

    파일 존재와 mtime 을 먼저 확인한 뒤에만 캐시 함수를 호출한다. 따라서
    지연 저장 중(파일 없음)의 b"" 가 300초 캐시에 고정되지 않는다.
    """
    if not pdf_path:
        return b""
    try:
        stat = os.stat(pdf_path)
    except OSError:
        return b""
    if stat.st_size <= 0:
        return b""
    try:
        return _read_pdf_bytes_cached(pdf_path, stat.st_mtime_ns)
    except (OSError, PDFProcessingError) as e:
        logger.error(f"PDF 파일 읽기 실패 ({pdf_path}): {e}")
        return b""


def _get_pdf_total_pages(pdf_path: str) -> int | None:
    """PDF 총 페이지 수 반환. 열 수 없으면 None (절대 raise하지 않음).

    파일이 없으면 캐시 함수를 호출하지 않아 None 캐시 오염을 막는다.
    실제 열기/페이지 수 계산은 공용 ``get_pdf_page_count`` 에 위임한다.
    """
    if not pdf_path:
        return None
    try:
        stat = os.stat(pdf_path)
    except OSError:
        return None
    if stat.st_size <= 0:
        return None
    try:
        return _read_pdf_total_pages_cached(pdf_path, stat.st_mtime_ns)
    except (OSError, ValueError) as e:
        logger.error(f"PDF 페이지 수 조회 실패 ({pdf_path}): {e}")
        return None


def _get_pending_page_bytes(page: int, file_hash: str | None = None) -> bytes:
    """디스크 기록 전 메모리 업로드 바이트에서 단일 페이지를 추출한다."""
    session_id = SessionManager.get_session_id()
    pending = _get_pending_upload_bytes(session_id, expected_file_hash=file_hash)
    if not pending:
        return b""
    try:
        import pymupdf as fitz

        with fitz.open(stream=pending, filetype="pdf") as doc:
            return _extract_page_bytes(doc, page)
    except Exception as e:
        logger.warning(f"[PDF] 메모리 폴백 {page}페이지 추출 실패: {e}")
        return b""


def _get_pdf_page_bytes(pdf_path: str, file_hash: str, page: int) -> bytes:
    """1페이지 추출: 원본 doc.select 대신 insert_pdf 클로닝으로 타 페이지 객체 검사 오버헤드 제거.

    디스크 파일이 아직 없으면(지연 저장 중) 메모리 업로드 바이트로 폴백해
    저장 완료 전 페이지 이동도 정상 동작하게 한다.
    """
    if not pdf_path or page < 1:
        return b""
    try:
        stat = os.stat(pdf_path)
    except OSError:
        return _get_pending_page_bytes(page, file_hash=file_hash)
    if stat.st_size <= 0:
        return _get_pending_page_bytes(page, file_hash=file_hash)
    try:
        return _read_pdf_page_bytes_cached(pdf_path, file_hash, page, stat.st_mtime_ns)
    except Exception as e:
        logger.warning(f"[PDF] {page}페이지 추출 실패 ({pdf_path}): {e}")
        return b""


def _valid_annotations(annotations: object) -> list[dict]:
    """Annotations safe to hand to ``pdf_viewer`` on either render path.

    Drops non-dict entries, entries without a strict integer page, and
    entries whose stated geometry is non-numeric, non-finite, negative, or
    non-positive in size. Unstated fields pass through untouched, matching
    the memo guard in ``cache.coord_cache``.
    """
    if not isinstance(annotations, (list, tuple)):
        return []
    valid: list[dict] = []
    for item in annotations:
        if not isinstance(item, dict):
            continue
        if coerce_page(item.get("page")) is None:
            continue
        ok = True
        for key in ("x", "y", "width", "height"):
            if key not in item:
                continue
            parsed = finite_coord_value(item[key])
            if parsed is None:
                ok = False
                break
            if key in ("x", "y") and parsed < 0:
                ok = False
                break
            if key in ("width", "height") and parsed <= 0:
                ok = False
                break
        if ok:
            valid.append(dict(item))
    return valid


def _page_scoped_annotations(annotations: list, current_page: int) -> list[dict]:
    """현재 페이지 주석만 골라 1페이지 기준으로 변환한다.

    x, y, width, height, color 등 나머지 키는 손대지 않는다: 이 좌표들은
    fitz/PDF-point 기준 페이지 상대값이라 추출된 단일 페이지에서도 이미
    정확하므로, 바뀌는 것은 페이지 순서값뿐이다 (추출본에서는 1).
    입력 dict는 절대 변경하지 않고 복사본에 page=1을 담아 반환한다.
    """
    if not annotations:
        return []
    scoped: list[dict] = []
    for item in annotations:
        if not isinstance(item, dict):
            continue
        # Strict page coercion (shared single source): int(1.5) would
        # truncate to page 1 and int(inf) raises OverflowError.
        page_no = coerce_page(item.get("page"))
        if page_no is None or page_no != current_page:
            continue
        moved = dict(item)
        moved["page"] = 1
        scoped.append(moved)
    return scoped


# ---------------------------------------------------------------------------
# Navigation callbacks (module-level to avoid per-rerun recreation)
# ---------------------------------------------------------------------------


def _navigate(delta: int, total_pages: int | None = None) -> None:
    """Move by ``delta`` pages (clamped), syncing state + nav input (D4/D5)."""
    current = int(SessionManager.get("current_page", 1))
    if total_pages is None:
        target = max(1, current + delta)
    else:
        target = min(total_pages, max(1, current + delta))
    navigate_to_page(target)


def _on_prev_click(total_pages: int | None = None) -> None:
    """이전 페이지로 이동 (네비게이션 버튼 콜백, cached total 사용)."""
    _navigate(-1, total_pages)


def _on_next_click_callback(total_pages: int | None = None) -> None:
    """다음 페이지 네비게이션 콜백 (module-level).

    total은 렌더 시 resolve된 캐시 값을 args로 전달받는다 — 콜백에서
    재조회하지 않아 렌더당 resolve 1회를 보장한다 (fragment deps 축소).
    """
    _navigate(1, total_pages)


def _on_page_change(
    widget_key_or_total: str | int | None = None,
    total_pages: int | None = None,
) -> None:
    """페이지 번호 입력 변경 시 (number_input on_change 콜백).

    - 위젯 연동 호출: _on_page_change(widget_key, total_pages)
    - 기존/테스트 호환 호출: _on_page_change(total_pages)
    """
    raw = None
    total = None

    if isinstance(widget_key_or_total, str):
        # 신규 규격: 위젯 키를 직접 전달받아 해당 위젯의 변경값을 즉시 획득
        raw = st.session_state.get(widget_key_or_total)
        total = total_pages
    elif isinstance(widget_key_or_total, int):
        # 레거시 및 단위 테스트 호환: 단일 정수 인자가 total_pages로 들어온 경우
        total = widget_key_or_total
        current = SessionManager.get("current_page", 1)
        expected_key = f"{PDF_NAV_INPUT_KEY}_{current}"
        raw = st.session_state.get(expected_key)
        if raw is None:
            raw = st.session_state.get(PDF_NAV_INPUT_KEY)
    else:
        total = total_pages
        current = SessionManager.get("current_page", 1)
        expected_key = f"{PDF_NAV_INPUT_KEY}_{current}"
        raw = st.session_state.get(expected_key)
        if raw is None:
            raw = st.session_state.get(PDF_NAV_INPUT_KEY)

    if total is None or raw is None:
        return
    try:
        new_page = int(raw)
    except (TypeError, ValueError):
        return
    navigate_to_page(min(total, max(1, new_page)))


# ---------------------------------------------------------------------------
# PDF state resolution
# ---------------------------------------------------------------------------


def _resolve_pdf_state() -> dict | None:
    """Resolve current PDF state from session.

    Returns dict with keys: pdf_path, file_hash, total_pages, current_page.
    Returns None if no PDF is loaded or PDF is invalid.
    Handles external page navigation (e.g., from chat references via pdf_target_page).

    pdf_target_page는 일회성 점프 토큰이다:
    - dict {"page": int, "source": "auto"|"manual", "ts": float} 형식.
      (uiux-fix-p1 INT-1: "auto" 소스는 더 이상 생성되지 않음 — 자동 점프 제거.
      수동 참조 버튼(chat.py)이 "manual" 토큰만 생성한다.)
    - source=="auto"인데 manual_nav_ts가 토큰의 ts보다 크면 사용자가 더 최근에
      수동 네비게이션한 것이므로 토큰을 폐기하고 점프하지 않는다.
      (레거시 "auto" 토큰과 방어적 처리를 위해 로직은 유지)
    - 레거시 int 값도 수용한다 (source="manual" 취급).
    """
    sid = SessionManager.get_session_id()
    pdf_path_raw = SessionManager.get("pdf_file_path", session_id=sid)
    if not pdf_path_raw:
        # PDF를 소비할 수 없는 상태: 일회성 점프 토큰이 남아 이후 PDF 로드 시
        # 옛 문서 페이지로 자동 점프하지 않도록 self-clean 한다.
        SessionManager.delete(PDF_TARGET_PAGE_KEY, session_id=sid)
        st.session_state.pop(PDF_TARGET_PAGE_KEY, None)
        return None

    pdf_path = os.path.abspath(pdf_path_raw)
    file_hash = SessionManager.get("file_hash", "none", session_id=sid)

    # [최적화] 1. 세션에 캐시된 total_pages 확인 — 캐시는 캐싱 시점의
    # file_hash와 함께 있어야 한다 (round-6 interrogate pin): 문서가
    # 교체되면 이전 문서의 페이지 수를 물려받지 않도록 지문을 대조한다.
    cached_total = SessionManager.get("total_pages", session_id=sid)
    cached_total_hash = SessionManager.get("total_pages_file_hash", None, sid)
    total_pages = (
        cached_total
        if isinstance(cached_total, int)
        and cached_total > 0
        and cached_total_hash == file_hash
        else None
    )

    # [FAST-PATH 우선순위 보장] 1페이지 미리보기가 유효하면 디스크 I/O를 기다리지 않고 우선 1페이지 허용
    preview = SessionManager.get("first_page_preview", session_id=sid)
    has_valid_preview = (
        isinstance(preview, dict)
        and preview.get("file_hash") == file_hash
        and bool(preview.get("bytes"))
    )

    if not total_pages:
        try:
            # _get_pdf_total_pages는 @safe_cache_data로 캐싱되어 0.5ms 미만 소요
            total_pages = _get_pdf_total_pages(pdf_path)
            if total_pages:
                SessionManager.set("total_pages", total_pages, session_id=sid)
                SessionManager.set("total_pages_file_hash", file_hash, session_id=sid)
        except Exception as e:
            logger.error(f"PDF 페이지 수 조회 중 오류: {e}", exc_info=True)
            total_pages = None

        # 실제 파일로부터 페이지 수 조회가 불가능한 극단적 경우에만 1페이지 미리보기로 폴백
        if not total_pages and has_valid_preview:
            total_pages = 1
            logger.info(
                "[PDF] total_pages 산출 지연/실패로 1페이지 미리보기를 통해 임시 확정"
            )

    if not total_pages:
        SessionManager.delete(PDF_TARGET_PAGE_KEY, session_id=sid)
        st.session_state.pop(PDF_TARGET_PAGE_KEY, None)
        return None

    # Handle external page navigation (e.g., from chat references)
    target = SessionManager.get(PDF_TARGET_PAGE_KEY, _TOKEN_ABSENT, session_id=sid)
    if target is not _TOKEN_ABSENT:
        page: int | None = None
        source = "manual"
        ts = 0.0
        malformed = False
        raw_page: object = target.get("page") if isinstance(target, dict) else target
        if isinstance(target, dict):
            source = target.get("source", "manual")
            try:
                ts = float(target.get("ts", 0) or 0)
            except (TypeError, ValueError, OverflowError):
                malformed = True
            if not math.isfinite(ts):
                malformed = True
        # Plain ints keep the legacy clamp-to-range meaning (0 -> page 1);
        # every other shape goes through the shared coercion.
        if isinstance(raw_page, int) and not isinstance(raw_page, bool):
            page = max(1, raw_page)
        else:
            page = coerce_page(raw_page)
        if malformed or page is None:
            # 형식 오류 토큰: 폴링마다 재평가되지 않도록 폐기하고 폴스루한다.
            SessionManager.delete(PDF_TARGET_PAGE_KEY, session_id=sid)
            st.session_state.pop(PDF_TARGET_PAGE_KEY, None)
        elif (
            source == "auto"
            and _safe_ts(SessionManager.get(MANUAL_NAV_TS_KEY, 0, session_id=sid)) > ts
        ):
            # 사용자가 자동 점프 토큰 설정 이후 더 최근에 수동 네비게이션함
            # → 토큰 폐기 (점프 없음), 정상 nav-input 분기로 폴스루.
            SessionManager.delete(PDF_TARGET_PAGE_KEY, session_id=sid)
            st.session_state.pop(PDF_TARGET_PAGE_KEY, None)
        else:
            current_page = min(page, total_pages)
            SessionManager.set("current_page", current_page, session_id=sid)
            # pdf_target_page는 일회성 소비: 점프 적용 후 키를 삭제하여
            # 사용자가 수동 네비게이션으로 벗어나도 매 rerun마다 참조 페이지로
            # 되돌아가지 않도록 보장한다. 점프한 페이지를 네비 입력 위젯에도
            # 동기화한다: navigate_to_page()가 콜백 단계에서 위젯 키를 쓰지만,
            # 토큰 소비 경로는 콜백을 거치지 않으므로 여기서 직접 맞춘다.
            # 위젯 생성 이전의 대입이므로 Streamlit 규약상 허용된다.
            SessionManager.delete(PDF_TARGET_PAGE_KEY, session_id=sid)
            st.session_state.pop(PDF_TARGET_PAGE_KEY, None)
            # st.session_state[PDF_NAV_INPUT_KEY] 직접 대입 제거 (Streamlit 1.60 규격 준수:
            # 위젯 생성 전/후 직접 세션 위젯 키 수정 대신 세션 관리자의 current_page와
            # render_pdf_controls 내부의 상태 분기값에 의존하여 stale/StreamlitAPIException 방지)
            return {
                "pdf_path": pdf_path,
                "file_hash": file_hash,
                "total_pages": total_pages,
                "current_page": current_page,
            }

    # 위젯 상태(sticky key)보다 매니저(SessionManager.current_page)가 우선한다:
    # 모든 네비게이션(버튼/입력/참조점프/새파일)은 단일 navigate_to_page() 경로로
    # 매니저에 먼저 기록되므로, 오래된 위젯 값이 매니저를 덮어쓰면 버튼 이동이
    # 무효화된다. 사용자 입력은 on_change 콜백이 매니저에 동기화하므로 여기서
    # 다시 읽을 필요가 없으며, 위젯 default는 렌더 시 매니저에서 받는다.
    try:
        managed_page = int(SessionManager.get("current_page", 1, session_id=sid) or 1)
    except (TypeError, ValueError):
        managed_page = 1
    current_page = min(max(1, managed_page), total_pages)
    if managed_page != current_page:
        SessionManager.set("current_page", current_page, session_id=sid)

    return {
        "pdf_path": pdf_path,
        "file_hash": file_hash,
        "total_pages": total_pages,
        "current_page": current_page,
    }


# ---------------------------------------------------------------------------
# 문서 내 내비게이션: 목차 익스팬더 + 문서 내 검색 (컨트롤 바 아래)
# ---------------------------------------------------------------------------

# 렌더 비용을 제한한다: 수백 엔트리 목차/수백 페이지 검색 결과가 매
# fragment rerun마다 위젯으로 직렬화되지 않도록 상한을 둔다.
_TOC_MAX_ROWS = 150
_SEARCH_MAX_ROWS = 50

# 화면 높이 제한: 목록이 뷰어 컬럼을 뷰포트 너머로 밀어내지 않도록 고정
# 높이의 스크롤 컨테이너에 담는다 (행 상한은 직렬화 비용, 이 상한은 레이아웃).
_TOC_LIST_HEIGHT = 300
_SEARCH_LIST_HEIGHT = 220


def _render_doc_nav(state: dict | None) -> None:
    """목차/검색 팝오버. 컨트롤 바 안에 두어 PDF 컬럼 높이를 전혀 쓰지 않는다.

    컨트롤 바는 CSS 계약상 컬럼의 마지막 자식이어야 sticky 하단 고정이
    동작한다(main.css 'PDF controls bar'). 목차/검색을 바 아래에 쌓으면
    컬럼이 뷰포트 밖으로 밀려나므로, 오버레이 패널로 띄운다.
    """
    if not state:
        return
    with st.popover(t("viewer_nav_label"), width="stretch"):
        tab_toc, tab_search = st.tabs([t("viewer_toc_tab"), t("viewer_search_tab")])
        with tab_toc:
            _render_doc_toc(state)
        with tab_search:
            _render_doc_search(state)


def _render_doc_toc(state: dict) -> None:
    """문서 목차 탭. 엔트리 클릭은 navigate_to_page 단일 점프 경로."""
    toc = _get_pdf_toc(str(state["pdf_path"]))
    if not toc:
        st.caption(t("viewer_toc_empty"))
        return
    total_pages = int(state.get("total_pages") or 0)
    file_hash = str(state["file_hash"])
    shown = toc[:_TOC_MAX_ROWS]
    st.caption(t("viewer_toc_label").format(n=len(toc)))
    # 고정 높이 스크롤 컨테이너: 엔트가 아무리 많아도 패널 높이를 늘리지 않는다.
    with st.container(height=_TOC_LIST_HEIGHT, border=False):
        for idx, (level, title, page) in enumerate(shown):
            if total_pages > 0:
                page = min(max(1, page), total_pages)
            # 위계는 U+00A0 들여쓰기로 표현한다 (HTML 공백 접힘 회피).
            indent = "\u00a0" * 3 * max(0, level - 1)
            st.button(
                f"{indent}{title} · {page}",
                key=(
                    f"toc_jump_{file_hash[:16]}_{idx}_"
                    f"{page}_{fast_hash(title, length=6)}"
                ),
                on_click=navigate_to_page,
                args=(page,),
                width="stretch",
                help=t("viewer_toc_jump_help"),
            )
    if len(toc) > len(shown):
        st.caption(t("viewer_toc_truncated").format(shown=len(shown), total=len(toc)))


def _render_doc_search(state: dict) -> None:
    """문서 내 검색: 쿼리는 위젯에, 결과는 세션 스토어에 (file_hash 가드).

    검색 실행은 버튼 클릭 시 한 번뿐이다 (rerun마다 재계산 금지 — 전 페이지
    스캔은 고비용). 저장 결과는 문서 교체 시 file_hash 불일치로 무효화된다.
    """
    sid = SessionManager.get_session_id()
    file_hash = str(state["file_hash"])
    query = str(
        st.text_input(
            t("viewer_search_label"),
            key=PDF_SEARCH_INPUT_KEY,
            placeholder=t("viewer_search_placeholder"),
            max_chars=120,
        )
        or ""
    ).strip()
    if st.button(t("viewer_search_btn"), key="btn_pdf_search_v1"):
        if not query:
            SessionManager.delete("pdf_search_results", session_id=sid)
            SessionManager.delete("pdf_search_query", session_id=sid)
        else:
            # 다중 키는 kwargs 배치가 세션 락을 한 번에 보유한다 (원자 쓰기).
            SessionManager.set(
                session_id=sid,
                pdf_search_results=_search_pdf_query(str(state["pdf_path"]), query),
                pdf_search_query=query,
                pdf_search_file_hash=file_hash,
            )

    if SessionManager.get("pdf_search_file_hash", session_id=sid) != file_hash:
        return
    results_raw = SessionManager.get("pdf_search_results", [], session_id=sid) or []
    stored_query = str(SessionManager.get("pdf_search_query", "", session_id=sid) or "")
    results: list[tuple[int, int]] = []
    if isinstance(results_raw, list):
        for item in results_raw:
            parsed = _parse_search_row(item)
            if parsed is not None:
                results.append(parsed)
    if not results:
        if stored_query:
            st.caption(t("viewer_search_empty").format(q=stored_query))
        return

    total_hits = sum(count for _, count in results)
    st.caption(
        t("viewer_search_summary").format(
            q=stored_query, pages=len(results), hits=total_hits
        )
    )
    total_pages = int(state.get("total_pages") or 0)
    shown = results[:_SEARCH_MAX_ROWS]
    # 고정 높이 스크롤 컨테이너: 결과가 많아도 컬럼을 뷰포트 너머로 밀지 않는다.
    with st.container(height=_SEARCH_LIST_HEIGHT, border=False):
        for page, count in shown:
            if total_pages > 0:
                page = min(max(1, page), total_pages)
            st.button(
                t("viewer_search_hit").format(page=page, count=count),
                key=f"search_jump_{file_hash[:16]}_{page}",
                on_click=navigate_to_page,
                args=(page,),
                width="stretch",
            )
    if len(results) > len(shown):
        st.caption(
            t("viewer_search_truncated").format(shown=len(shown), total=len(results))
        )


# ---------------------------------------------------------------------------
# Fragment: PDF 뷰어 + 네비게이션 컨트롤 (단일 fragment)
# ---------------------------------------------------------------------------


@st.fragment()
def render_pdf_area():
    """PDF 뷰어 + 네비게이션 컨트롤을 렌더링하는 단일 fragment.

    run_every 폴링 없이 동작한다(원래 2s 폴링의 소비 대상 재분석 결과):
    - pdf_annotations: 답변 완료 시 `_finalize_pdf_side_effects` 또는 비동기
      prewarm 콜백(`_make_prewarm_done_callback`)이 현재 페이지 주석 변경을
      감지해 필요 시에만 리런을 트리거한다.
    - pdf_target_page(수동 참조 점프): on_click 콜백(_handle_page_jump/_handle_doc_jump)이
      설정하고, 버튼 클릭이 유발하는 다음 전체 rerun에서 _resolve_pdf_state가 소비한다.
      Callback-phase st.rerun()은 no-op 경고를 유발하므로 사용하지 않는다.
    - 페이지/current_page: 네비 컨트롤의 on_click/on_change 콜백이 fragment rerun을
      발생시키고, `pdf_viewer_key`의 페이지 키 변경으로 컴포넌트가 remount된다.
    따라서 모든 뷰어 갱신은 명시적 rerun 경로로 전달되며, 유휴 폴링 타이머가 없어
    무조건 재렌더(2s마다 PDF 재전송)를 제거한다. (fix-001-polling-fragments)
    뷰어와 컨트롤이 한 fragment이므로 컨트롤 클릭도 뷰어를 함께 재실행한다.

    손상/지원 불가 PDF는 스크립트를 죽이지 않고 뷰어 영역 안에서 오류로
    격리하여 렌더링한다. 어떤 예외도 이 함수 밖으로 새어나가지 않는다.
    """
    try:
        _warm_pdf_viewer_component()
        state = _resolve_pdf_state()
        _render_coord_cache_warnings()
        if state is None:
            pdf_path = SessionManager.get("pdf_file_path")
            if pdf_path and os.path.exists(os.path.abspath(str(pdf_path))):
                show_pdf_error("open")
            else:
                st.info(t("viewer_no_pdf"))
            return
        render_pdf_viewer(state["pdf_path"], state["current_page"], state["file_hash"])
        # 컨트롤 바(목차/검색 팝오버 포함)는 반드시 컬럼의 마지막 요소다.
        # 뒤에 자식을 추가하면 sticky 하단 고정이 깨지고 컬럼이 뷰포트를 넘는다.
        render_pdf_controls(state["current_page"], state["total_pages"], state)
    except Exception as e:
        logger.error(f"PDF 뷰어 영역 오류: {e}", exc_info=True)
        show_pdf_error("open")


def render_pdf_viewer(pdf_path, current_page, file_hash):
    try:
        pdf_viewer = _load_pdf_viewer_component()

        sid = SessionManager.get_session_id()
        # Validate once at this boundary so both the single-page and the
        # full-document fallback paths only ever hand pdf_viewer dicts
        # with a strict page and finite stated geometry.
        annotations = _valid_annotations(resolve_pdf_annotations(sid, file_hash))
        scoped_annotations = _page_scoped_annotations(annotations, current_page)
        annotations_sig = (
            fast_hash(
                json.dumps(scoped_annotations, sort_keys=True, default=str),
                length=8,
            )
            if scoped_annotations
            else ""
        )
        viewer_key = pdf_viewer_key(file_hash, current_page, annotations_sig)

        # [FAST-PATH] 1페이지는 업로드 검증 단계에서 선행 추출된 메모리
        # 바이트가 있으면 디스크 재오픈/재파싱 없이 즉시 렌더링한다.
        page_bytes = b""
        if current_page == 1:
            preview = SessionManager.get("first_page_preview", session_id=sid)
            if (
                isinstance(preview, dict)
                and preview.get("file_hash") == file_hash
                and isinstance(preview.get("bytes"), bytes)
                and preview["bytes"]
            ):
                page_bytes = preview["bytes"]

        # 단일 페이지 우선: 전체 문서 재전송을 피한다.
        if not page_bytes:
            page_bytes = _get_pdf_page_bytes(pdf_path, file_hash, current_page)
        if page_bytes:
            pdf_viewer(
                input=page_bytes,
                render_text=True,
                pages_to_render=[1],
                annotations=scoped_annotations,
                annotation_outline_size=2,
                scroll_behavior="instant",
                key=viewer_key,
            )
            if current_page == 1:
                start_time = SessionManager.get(
                    "pdf_upload_start_time", None, session_id=sid
                )
                if isinstance(start_time, (int, float)) and start_time > 0:
                    elapsed = time.perf_counter() - float(start_time)
                    logger.info(
                        "[PERF] PDF upload to first page render took %.3fs", elapsed
                    )
                    SessionManager.delete("pdf_upload_start_time", session_id=sid)
            return

        pdf_bytes = _get_pdf_bytes(pdf_path)
        if not pdf_bytes:
            show_pdf_error("data")
            return

        pdf_viewer(
            input=pdf_bytes,
            render_text=True,
            pages_to_render=[current_page],
            annotations=annotations,
            annotation_outline_size=2,
            scroll_behavior="instant",
            key=viewer_key,
        )
        if current_page == 1:
            start_time = SessionManager.get(
                "pdf_upload_start_time", None, session_id=sid
            )
            if isinstance(start_time, (int, float)) and start_time > 0:
                elapsed = time.perf_counter() - float(start_time)
                logger.info(
                    "[PERF] PDF upload to first page render took %.3fs", elapsed
                )
                SessionManager.delete("pdf_upload_start_time", session_id=sid)
    except PDFProcessingError as e:
        logger.error(f"PDF 처리 오류: {e}")
        ui_error(t("pdf_error_viewer"))
    except Exception as e:
        logger.error(f"PDF 뷰어 렌더링 오류: {e}", exc_info=True)
        ui_error(t("pdf_error_render"))


def render_pdf_controls(current_page, total_pages, state: dict | None = None):
    try:
        # 1. current_page의 유효 범위를 1 ~ total_pages로 엄격히 제한
        current_page = min(max(1, int(current_page)), total_pages)

        col_prev, col_page, col_next, col_nav = st.columns(
            [1, 2, 1, 1], gap="small", vertical_alignment="center"
        )

        with col_prev:
            st.button(
                t("nav_prev"),
                width="stretch",
                key="btn_nav_prev_v6",
                disabled=current_page <= 1,
                on_click=_on_prev_click,
                args=(total_pages,),
            )
        with col_page:
            dyn_key = f"{PDF_NAV_INPUT_KEY}_{current_page}"
            # 이전 페이지 번호 입력 위젯 키 정리 (메모리 누수 및 세션 상태 잔재 방지)
            for k in list(st.session_state.keys()):
                if str(k).startswith(f"{PDF_NAV_INPUT_KEY}_") and k != dyn_key:
                    st.session_state.pop(k, None)

            # 한 줄 표시: 라벨은 접어도 Streamlit이 aria-label로 이름을 유지한다.
            # 전체 페이지 수를 같은 행의 caption으로 붙여 3줄을 1줄로 압축한다.
            with st.container(horizontal=True, vertical_alignment="center"):
                st.number_input(
                    t("pdf_page_label"),
                    min_value=1,
                    max_value=total_pages,
                    value=current_page,
                    key=dyn_key,
                    on_change=_on_page_change,
                    args=(total_pages,),
                    label_visibility="collapsed",
                    width=70,
                )
                st.caption(t("pdf_page_count").format(total=total_pages))

        with col_next:
            st.button(
                t("nav_next"),
                width="stretch",
                key="btn_nav_next_v6",
                disabled=current_page >= total_pages,
                on_click=_on_next_click_callback,
                args=(total_pages,),
            )

        with col_nav:
            _render_doc_nav(state)

    except Exception as e:
        logger.error(f"PDF 컨트롤바 오류: {e}", exc_info=True)
