"""
PDF 문서 로딩 및 텍스트 추출을 담당하는 모듈.
PyMuPDF4LLM을 사용하여 초고속으로 구조적 마크다운을 추출하며 RAG 최적화 청킹을 수행합니다.
"""

import asyncio
import contextlib
import logging
import os
import re
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from langchain_core.documents import Document

from common.doc_fields import get_doc_metadata
from common.exceptions import (
    PDFProcessingError,
)
from common.pdf_utils import open_pdf_document
from common.utils import compute_file_hash as _utils_compute_file_hash
from core.session import SessionManager
from services.monitoring.performance_monitor import (
    OperationType,
    get_performance_monitor,
)

logger = logging.getLogger(__name__)

_OCR_SILENCED = False
_OCR_SILENCE_LOCK = threading.Lock()
_LAYOUT_CONFIGURED = False
_LAYOUT_CONFIG_LOCK = threading.Lock()


def _silence_pymupdf_messages() -> None:
    """PyMuPDF 콘솔 메시지를 logging 경로로 전환한다 (경량, OCR 임포트 없음).

    ``=== Document parser messages ===`` + ``Using RapidOCR ...`` 줄은
    ``pymupdf.message()`` 경유이므로 ``set_messages(text="logging:...")`` 로
    ``pymupdf`` 로거(DEBUG)로 전환한다. ``logging_config`` 가 해당 로거를
    WARNING으로 억제하므로 기본 콘솔에서 사라진다.

    무거운 OCR 서브패키지 import는 여기서 수행하지 않는다 (부팅 지연 방지).
    실제 PDF 파싱 진입 시 ``_ensure_ocr_silenced`` 가 1회 담당한다.
    """
    try:
        import pymupdf

        pymupdf.set_messages(text="logging:level=10,name=pymupdf")
    except Exception:
        logger.debug("Failed to silence pymupdf messages", exc_info=True)


_silence_pymupdf_messages()


def _ensure_ocr_silenced() -> None:
    """실제 PDF 파싱 진입 시점에만 OCR 서브모듈을 1회 선행 import한다.

    ``rapidocr_api using backend`` 1줄은 OCR 서브모듈 import 시점 print라
    stdout 억제 하에 선행 import해 노이즈를 막는다. 부팅 시점이 아니라 추출
    호출 시점에 실행되므로 첫 화면 렌더가 OCR/ONNX 로드에 블로킹되지 않는다.
    """
    global _OCR_SILENCED

    if _OCR_SILENCED:
        return
    with _OCR_SILENCE_LOCK:
        if _OCR_SILENCED:
            return
        try:
            import importlib
            import io

            with contextlib.redirect_stdout(io.StringIO()):
                for _mod in (
                    "pymupdf4llm.ocr.rapidocr_api",
                    "pymupdf4llm.ocr.paddleocr_api",
                ):
                    with contextlib.suppress(Exception):
                        importlib.import_module(_mod)
        except Exception:
            logger.debug("OCR submodule silencing failed", exc_info=True)
        _OCR_SILENCED = True


def _configure_pymupdf_layout(parsing_config: dict[str, Any]) -> None:
    """PyMuPDF4LLM의 ONNX 레이아웃 파서 사용 여부를 1회 설정한다.

    pymupdf4llm 2.x는 import 시 레이아웃 GNN을 기본 활성화한다. 실측에서
    20쪽 PDF 추출 10.8s 중 8.3s가 페이지별 ``get_layout()``이었고, 레거시
    경로는 동일 문서를 5.9s에 추출했다. ``parsing.use_layout`` 기본값은
    false이며, true로 명시하면 이전 경로를 유지한다.
    """
    global _LAYOUT_CONFIGURED

    if _LAYOUT_CONFIGURED:
        return
    with _LAYOUT_CONFIG_LOCK:
        if _LAYOUT_CONFIGURED:
            return
        import pymupdf4llm

        use_layout = getattr(pymupdf4llm, "use_layout", None)
        if callable(use_layout):
            use_layout(bool(parsing_config.get("use_layout", False)))
        _LAYOUT_CONFIGURED = True


def compute_file_hash(file_path: str, data: bytes | None = None) -> str:
    """파일 또는 데이터의 SHA256 해시를 계산합니다.

    공용 구현은 ``common.utils.compute_file_hash`` 를 참조합니다 (R: Group 4).
    """
    return _utils_compute_file_hash(file_path, data=data)


def _words_bbox(words: list[Any]) -> list[float] | None:
    """단어 좌표 리스트의 실제 텍스트 영역 bbox ``[x0, y0, x1, y1]``를 계산합니다."""
    if not words:
        return None

    min_x0 = min_y0 = float("inf")
    max_x1 = max_y1 = float("-inf")
    has_valid = False

    for w in words:
        with contextlib.suppress(KeyError, TypeError, ValueError):
            if isinstance(w, (tuple, list)) and len(w) >= 4:
                x0, y0, x1, y1 = float(w[0]), float(w[1]), float(w[2]), float(w[3])
            elif isinstance(w, dict):
                x0, y0, x1, y1 = (
                    float(w["x0"]),
                    float(w["y0"]),
                    float(w["x1"]),
                    float(w["y1"]),
                )
            else:
                continue

            if x0 < min_x0:
                min_x0 = x0
            if y0 < min_y0:
                min_y0 = y0
            if x1 > max_x1:
                max_x1 = x1
            if y1 > max_y1:
                max_y1 = y1
            has_valid = True

    return [min_x0, min_y0, max_x1, max_y1] if has_valid else None


def _extraction_progress_pct(page_number: int, total_pages: int) -> int:
    """텍스트 추출 단계의 중간 진행률 (5% → 45%)을 계산합니다."""
    if total_pages <= 0:
        return 45
    return round(5 + 40 * (page_number / total_pages))


def emit_progress(
    on_progress: Callable[[int], Any] | None, pct: int, detail: str = ""
) -> None:
    """진행률을 보고합니다. (pct) 및 (pct, detail) 콜백 시그니처를 모두 지원합니다."""
    if on_progress is None:
        return
    try:
        on_progress(pct, detail=detail)  # type: ignore[call-arg]
    except TypeError:
        on_progress(pct)


# 단글자 볼드 드롭캡 정규화: "**M** odeling" -> "Modeling".
# PyMuPDF4LLM이 헤딩의 볼드 단글자를 "**X** " 형태로 추출하여 단어 중간에
# 공백이 끼워지는 왜곡을 유발하므로, 청킹/임베딩 전에 단글자 볼드만 좁게 교정한다.
# 멀티글자 볼드 (**CM3**)나 강조는 보존한다.
_RE_BOLD_INITIAL = re.compile(r"\*\*([A-Za-z])\*\*\s+")


def _normalize_markdown_bold_dropcaps(markdown: str) -> str:
    """단글자 볼드 드롭캡 패턴을 교정합니다 (예: '**M** odeling' -> 'Modeling')."""
    if not markdown:
        return markdown
    return _RE_BOLD_INITIAL.sub(r"\1", markdown)


def _parallel_extract_enabled() -> bool:
    """페이지 병렬 추출 허용 여부 (env RAG_PARALLEL_EXTRACT=1이면 강제 병렬).

    20쪽 기준 5쌍 교차 A/B에서 순차 추출 중앙값 5387.8 ms, 병렬(4 ranges)
    6026.8 ms로 순차가 앞섰다. pymupdf4llm의 ``find_tables``가 스레드 간
    자원을 공유해 워커 추가가 오히려 대기 시간을 늘리므로 기본은 순차로 둔다.
    대형 PDF에서는 ``RAG_PARALLEL_EXTRACT=1``로 병렬 경로를 선택할 수 있다.
    """
    return os.environ.get("RAG_PARALLEL_EXTRACT", "0") == "1"


# Hybrid table extraction gate. ``find_tables`` costs ~250ms/page, so
# pages are pre-scanned for ruled-table graphics and only candidate pages
# keep the configured strategy; the rest extract with
# ``table_strategy=None``. The scan must err toward candidates: routing a
# real table page to the plain path can drop cell text entirely (the
# plain extractor treats ruled-cell text as graphics), not just lose
# markdown formatting. Real tables come in two shapes, both gated here:
# (1) booktabs-style: >=2 long horizontal rules sharing an x-range (a
# header rule pair under one table heading) — verticals optional, since
# many published tables have none; (2) cell-segment grids: merged
# collinear segments form >=2 horizontals crossed by >=2 verticals;
# (3) any >=2 stroked cell rectangles. A lone header rule or a figure
# axis pair has no partner and stays plain. Doubt (scan error,
# mock-shaped pages, non-ruled strategy) falls back to the
# configured-strategy extraction for the whole range.
_TABLE_RULE_MERGE_TOL_PT = 2.0
_TABLE_MIN_HLINES = 2
_TABLE_MIN_VLINES = 2
_TABLE_MIN_STROKE_RECTS = 2
_TABLE_LONG_HLINE_PT = 120.0


def _merged_rule_spans(
    segments: list[tuple[float, float, float]],
) -> list[tuple[float, float, float]]:
    """Merge collinear segments on one axis into ruling spans.

    Each segment is ``(fixed, lo, hi)`` where ``fixed`` is the y (axis 0)
    or x (axis 1) coordinate. Segments on the same line whose intervals
    touch or overlap become one span — per-cell rules merge into the
    full-width ruling a table detector would see.
    """
    spans: list[tuple[float, float, float]] = []
    for fixed, lo, hi in sorted(segments):
        if spans and abs(spans[-1][0] - fixed) <= _TABLE_RULE_MERGE_TOL_PT:
            prev_fixed, prev_lo, prev_hi = spans[-1]
            if lo <= prev_hi + _TABLE_RULE_MERGE_TOL_PT:
                spans[-1] = (prev_fixed, min(prev_lo, lo), max(prev_hi, hi))
                continue
        spans.append((fixed, lo, hi))
    return spans


def _has_crossing_rules(
    h_segments: list[tuple[float, float, float]],
    v_segments: list[tuple[float, float, float]],
) -> bool:
    """True when some pair of horizontals is crossed by >=2 verticals.

    The span test is per h-pair, not page-wide: an unrelated rule above
    or below the table must not poison the grid verdict (round-2 pin —
    two tables on one page, or a stray header rule near a narrow grid).
    """
    if len(h_segments) < _TABLE_MIN_HLINES or len(v_segments) < _TABLE_MIN_VLINES:
        return False
    tol = _TABLE_RULE_MERGE_TOL_PT
    for i in range(len(h_segments)):
        for j in range(i + 1, len(h_segments)):
            lo_y, hi_y = sorted((h_segments[i][0], h_segments[j][0]))
            if hi_y - lo_y <= tol:
                continue
            crossing = sum(
                1
                for _f, vlo, vhi in v_segments
                if vlo <= lo_y + tol and vhi >= hi_y - tol
            )
            if crossing >= _TABLE_MIN_VLINES:
                return True
    for i in range(len(v_segments)):
        for j in range(i + 1, len(v_segments)):
            lo_x, hi_x = sorted((v_segments[i][0], v_segments[j][0]))
            if hi_x - lo_x <= tol:
                continue
            crossing = sum(
                1
                for _f, hlo, hhi in h_segments
                if hlo <= lo_x + tol and hhi >= hi_x - tol
            )
            if crossing >= _TABLE_MIN_HLINES:
                return True
    return False


def _has_booktabs_rules(
    h_spans: list[tuple[float, float, float]],
) -> bool:
    """True when >=2 long horizontal rules share an x-range (booktabs).

    Only rules at least ``_TABLE_LONG_HLINE_PT`` wide count, and a pair
    must overlap on x — stacked figure axes at different x-ranges do not
    pair up.
    """
    long_spans = [
        (fixed, lo, hi) for fixed, lo, hi in h_spans if hi - lo >= _TABLE_LONG_HLINE_PT
    ]
    if len(long_spans) < _TABLE_MIN_HLINES:
        return False
    for i in range(len(long_spans)):
        for j in range(i + 1, len(long_spans)):
            _, lo1, hi1 = long_spans[i]
            _, lo2, hi2 = long_spans[j]
            overlap = min(hi1, hi2) - max(lo1, lo2)
            if overlap >= _TABLE_LONG_HLINE_PT * 0.5:
                return True
    return False


def _table_candidate_pages(doc: Any, pages: list[int]) -> set[int]:
    """Pages whose vector graphics look like a ruled table.

    A page is a candidate when its merged ruling segments cross into a
    grid (the shape ``find_tables`` can detect) or it carries stroked
    cell rectangles. Raises ``TypeError``/``AttributeError`` on any
    unexpected page/drawing shape (including mock objects whose
    ``get_drawings()`` does not return a real list) — the caller falls
    back to the configured-strategy extraction for the whole range.
    """
    candidates: set[int] = set()
    for idx in pages:
        page = doc[idx]
        drawings = page.get_drawings()
        if not isinstance(drawings, list):
            raise TypeError(f"get_drawings() returned {type(drawings).__name__}")
        h_segments: list[tuple[float, float, float]] = []
        v_segments: list[tuple[float, float, float]] = []
        rects = 0
        for drawing in drawings:
            items = drawing.get("items")
            if items is None:
                items = []
            if not isinstance(items, list):
                raise TypeError(f"drawing items is {type(items).__name__}")
            for item in items:
                if not item:
                    continue
                kind = item[0]
                if kind == "l":
                    p1, p2 = item[1], item[2]
                    x1, y1, x2, y2 = float(p1.x), float(p1.y), float(p2.x), float(p2.y)
                    if abs(y1 - y2) <= 1.5 and abs(x1 - x2) > 1.5:
                        h_segments.append((y1, min(x1, x2), max(x1, x2)))
                    elif abs(x1 - x2) <= 1.5 and abs(y1 - y2) > 1.5:
                        v_segments.append((x1, min(y1, y2), max(y1, y2)))
                elif kind == "re":
                    rects += 1
        merged_h = _merged_rule_spans(h_segments)
        merged_v = _merged_rule_spans(v_segments)
        if (
            _has_crossing_rules(merged_h, merged_v)
            or _has_booktabs_rules(merged_h)
            or rects >= _TABLE_MIN_STROKE_RECTS
        ):
            candidates.add(idx)
    return candidates


def _to_markdown_pages(
    doc: Any,
    pages: list[int],
    *,
    table_strategy: Any,
    **kwargs: Any,
) -> Any:
    """Extract ``pages`` with pymupdf4llm, skipping ``find_tables`` on
    pages that cannot contain a ruled table.

    Single-call passthrough when the strategy is falsy or not a ruled-line
    strategy (``"text"`` detects borderless columns the ruling scan cannot
    see), the range has one page, every page is a candidate, the candidate
    scan fails, or a sub-extraction returns an unexpected chunk count — in
    every doubt the configured strategy extraction runs exactly as before.
    """
    import pymupdf4llm

    def _call(call_pages: list[int], strategy: Any) -> Any:
        return pymupdf4llm.to_markdown(
            doc,
            pages=call_pages,
            table_strategy=strategy,
            **kwargs,
        )

    if (
        not table_strategy
        or not str(table_strategy).startswith("lines")
        or len(pages) <= 1
    ):
        return _call(pages, table_strategy)
    try:
        candidates = _table_candidate_pages(doc, pages)
    except Exception:
        return _call(pages, table_strategy)
    if not candidates:
        try:
            return _call(pages, None)
        except Exception:
            return _call(pages, table_strategy)
    if len(candidates) == len(pages):
        return _call(pages, table_strategy)

    plain_positions = [i for i, p in enumerate(pages) if p not in candidates]
    strict_positions = [i for i, p in enumerate(pages) if p in candidates]
    try:
        plain_chunks = _call([pages[i] for i in plain_positions], None)
        strict_chunks = _call([pages[i] for i in strict_positions], table_strategy)
    except Exception:
        # A failed sub-extraction must not leak into the upstream
        # lines/graphics_limit=0 retry — it rewrites the whole document
        # under a different strategy. Degrade to the configured call.
        return _call(pages, table_strategy)
    if not isinstance(plain_chunks, list) or not isinstance(strict_chunks, list):
        return _call(pages, table_strategy)
    if len(plain_chunks) != len(plain_positions) or len(strict_chunks) != len(
        strict_positions
    ):
        return _call(pages, table_strategy)
    merged: list[Any] = [None] * len(pages)
    for pos, chunk in zip(plain_positions, plain_chunks, strict=True):
        merged[pos] = chunk
    for pos, chunk in zip(strict_positions, strict_chunks, strict=True):
        merged[pos] = chunk
    return merged


def _extract_markdown_range(
    file_path: str,
    pages: list[int],
    *,
    extract_words: bool,
    margins: list,
    table_strategy: str,
    graphics_limit: int,
    fontsize_limit: int,
    ignore_code: bool,
    write_images: bool,
) -> list:
    """페이지 범위 단위 PyMuPDF4LLM 추출 워커 (스레드별 자체 핸들).

    ``pages``는 0-based 페이지 번호 리스트. 실패 시 예외를 그대로 전달해
    호출부가 해당 범위를 C-Engine 단건 추출로 폴백한다.
    """
    _ensure_ocr_silenced()

    with open_pdf_document(file_path) as doc:
        chunks: Any = _to_markdown_pages(
            doc,
            pages,
            table_strategy=table_strategy,
            page_chunks=True,
            extract_words=extract_words,
            graphics_limit=graphics_limit,
            fontsize_limit=fontsize_limit,
            ignore_code=ignore_code,
            write_images=write_images,
            margins=margins,
        )
    if isinstance(chunks, list):
        for chunk in chunks:
            if isinstance(chunk, dict) and isinstance(chunk.get("text"), str):
                chunk["text"] = _normalize_markdown_bold_dropcaps(chunk["text"])
    return chunks if isinstance(chunks, list) else []


def _split_page_ranges(total_pages: int, workers: int) -> list[list[int]]:
    """페이지를 워커 수만큼 균등 분할 (순서 보장, 빈 범위 제외)."""
    workers = max(1, min(workers, total_pages))
    base, extra = divmod(total_pages, workers)
    ranges: list[list[int]] = []
    start = 0
    for i in range(workers):
        size = base + (1 if i < extra else 0)
        if size <= 0:
            continue
        ranges.append(list(range(start, start + size)))
        start += size
    return ranges


def _extract_markdown_parallel(
    file_path: str,
    total_pages: int,
    *,
    extract_words: bool,
    margins: list,
    table_strategy: str,
    graphics_limit: int,
    fontsize_limit: int,
    ignore_code: bool,
    write_images: bool,
    on_range_done: Callable[[int, int], Any] | None = None,
) -> tuple[list | None, list[int]]:
    """페이지 범위 병렬 추출. (병합 리스트/None, OCR 의심 범위 인덱스) 반환.

    범위 단위 실패는 None 마커로 남겨 호출부가 C-Engine 폴백으로 메운다
    (하이브리드 동등성 게이트: 표 깨짐 의심 범위는 순차 재추출과 동등).
    """
    import time as _time

    # UI 스레드와 CPU/GIL을 나눠 쓰도록 코어 절반(최대 4개)으로 제한한다.
    worker_cap = max(1, (os.cpu_count() or 4) // 2)
    max_workers = min(total_pages, worker_cap, 4) or 1
    ranges = _split_page_ranges(total_pages, max_workers)
    ordered: list[Any] = [None] * len(ranges)
    range_ms: dict[int, float] = {}
    failed = False
    t0 = _time.perf_counter()
    with ThreadPoolExecutor(max_workers=len(ranges)) as executor:
        future_to_idx = {
            executor.submit(
                _extract_markdown_range,
                file_path,
                pages,
                extract_words=extract_words,
                margins=margins,
                table_strategy=table_strategy,
                graphics_limit=graphics_limit,
                fontsize_limit=fontsize_limit,
                ignore_code=ignore_code,
                write_images=write_images,
            ): i
            for i, pages in enumerate(ranges)
        }
        range_start: dict[int, float] = {
            i: _time.perf_counter() for i in range(len(ranges))
        }
        for done, future in enumerate(as_completed(future_to_idx), start=1):
            idx = future_to_idx[future]
            range_ms[idx] = (_time.perf_counter() - range_start[idx]) * 1000.0
            try:
                ordered[idx] = future.result()
            except Exception as e:
                failed = True
                ordered[idx] = None
                logger.warning(
                    f"[RAG] [PDF] 병렬 범위 {idx} 추출 실패 — C-Engine 폴백: {e}"
                )
            if on_range_done is not None:
                with contextlib.suppress(Exception):
                    on_range_done(done, len(ranges))
    dt_ms = (_time.perf_counter() - t0) * 1000.0
    # P1-2: OCR 의심 범위 가시화 — 중앙값의 3배 초과 범위를 지연으로 표시.
    # pymupdf4llm은 OCR 사용 페이지를 구조적으로 노출하지 않으므로,
    # 범위 소요시간 분산으로 프록시한다 (텍스트 페이지는 수백ms, OCR은 수 초).
    slow_ranges: list[int] = []
    if range_ms:
        median_ms = sorted(range_ms.values())[len(range_ms) // 2]
        if median_ms > 0:
            slow_ranges = [idx for idx, ms in range_ms.items() if ms > median_ms * 3.0]
    logger.info(
        "[RAG] [PDF][TIMING] parallel_extract_ms=%.1f ranges=%d pages=%d "
        "failed=%s slow_ranges=%s",
        dt_ms,
        len(ranges),
        total_pages,
        failed,
        slow_ranges,
    )
    if any(r is None for r in ordered):
        return None, slow_ranges
    merged: list = []
    for part in ordered:
        merged.extend(part if isinstance(part, list) else [])
    # 동등성 게이트: 페이지 수 불일치면 전체 폴백 (표 분할 의심 포함)
    if len(merged) != total_pages:
        logger.warning(
            "[RAG] [PDF] 병렬 결과 페이지 수 불일치 "
            f"(got={len(merged)} expected={total_pages}) — 순차 폴백"
        )
        return None, slow_ranges
    return merged, slow_ranges


def _extract_markdown_via_thread(
    file_path: str,
    *,
    extract_words: bool,
    margins: list,
    table_strategy: str,
    graphics_limit: int,
    fontsize_limit: int,
    ignore_code: bool,
    write_images: bool,
) -> list:
    """PyMuPDF4LLM 마크다운 추출을 워커 스레드에서 실행하기 위한 sync 래퍼.

    fitz Document는 스레드 간 공유가 안전하지 않으므로 파일 경로로 자체 열어 사용합니다.
    """
    _ensure_ocr_silenced()
    import pymupdf4llm

    def _extract() -> list:
        return _to_markdown_pages(
            doc,
            list(range(len(doc))),
            table_strategy=table_strategy,
            page_chunks=True,
            extract_words=extract_words,
            graphics_limit=graphics_limit,
            fontsize_limit=fontsize_limit,
            ignore_code=ignore_code,
            write_images=write_images,
            margins=margins,
        )

    with open_pdf_document(file_path) as doc:
        try:
            chunks: Any = _extract()
        except Exception as layout_error:
            logger.warning(
                f"[RAG] [PDF] PyMuPDF4LLM 추출 오류 ({layout_error}). 테이블 제외 후 재시도합니다."
            )
            chunks = pymupdf4llm.to_markdown(
                doc,
                page_chunks=True,
                extract_words=extract_words,
                table_strategy="lines",
                graphics_limit=0,
                fontsize_limit=fontsize_limit,
                ignore_code=ignore_code,
                write_images=False,
                margins=margins,
            )
    # 청킹/임베딩 전 단글자 볼드 드롭캡 왜곡 교정 (F2)
    if isinstance(chunks, list):
        for chunk in chunks:
            if isinstance(chunk, dict) and isinstance(chunk.get("text"), str):
                chunk["text"] = _normalize_markdown_bold_dropcaps(chunk["text"])
    return chunks


def _extract_page_c_engine(
    file_path: str,
    page_idx: int,
    do_extract_words: bool,
) -> dict[str, Any]:
    """C-Engine 단일 페이지 추출 (스레드 안전: 스레드별 PDF 핸들 사용).

    PyMuPDF ``Document``/``page`` 객체는 스레드 간 공유가 안전하지 않으므로,
    워커는 반드시 자체 ``open_pdf_document`` 핸들을 열고 닫는다. 메인 스레드의
    ``doc`` 핸들을 절대 공유하지 않는다.
    """
    page_num = page_idx + 1
    with open_pdf_document(file_path) as page_doc:
        page = page_doc[page_idx]
        # C-Engine을 통한 안정적인 텍스트 추출
        text = page.get_text("text")

        # 정밀 하이라이팅을 위한 단어 좌표 목록 추출
        words: list[tuple[float, float, float, float, str]] = []
        if do_extract_words:
            try:
                raw_words = page.get_text("words")
                words = [
                    (float(w[0]), float(w[1]), float(w[2]), float(w[3]), str(w[4]))
                    for w in raw_words
                ]
            except Exception as word_e:
                logger.debug(f"단어 좌표 추출 실패 (스킵): {word_e}")

    return {
        "text": text,
        "metadata": {"page": page_num},
        "words": words,
        "tables": [],
    }


async def load_pdf_docs(
    file_path: str,
    file_name: str,
    on_progress: Callable[[int], Any] | None = None,
    file_bytes: bytes | None = None,
    session_id: str | None = None,
    file_hash: str | None = None,
) -> list[Document]:
    """
    PyMuPDF4LLM을 사용하여 문서를 페이지 단위 마크다운으로 변환하고 RAG용 Document 객체 리스트를 생성합니다.
    """
    from cache.coord_cache import coord_cache
    from common.config import HYDRATION_MODE, PARSING_CONFIG

    _configure_pymupdf_layout(PARSING_CONFIG)
    logger.info(f"[RAG] [LOAD] PDF 분석 시작: {file_name} (Mode: {HYDRATION_MODE})")
    with get_performance_monitor().track_operation(
        OperationType.PDF_LOADING, {"file": file_name}
    ) as op:
        try:
            SessionManager.add_status_log(
                "문서 구조 분석 및 마크다운 변환 중",
                session_id=session_id,
            )
            # context manager로 안전하게 PDF 핸들 관리
            with open_pdf_document(file_path) as doc:
                total_pages = len(doc)
                if file_hash is None:
                    file_hash = compute_file_hash(file_path, file_bytes)

                # 설정값 로드
                target_margins = PARSING_CONFIG.get("margins", [0, 72, 0, 72])
                table_strategy = PARSING_CONFIG.get("table_strategy", "lines_strict")

                # 인덱싱 속도 극대화: 단어 좌표 전수 추출 비활성화
                # 단어 좌표는 검색 시점에 document_hydrator가 필요한 페이지만 Lazy로 추출하여 캐싱함
                do_extract_words = False

                try:
                    parallel_ok = _parallel_extract_enabled() and total_pages > 4
                    # Accumulator shared by the parallel → sequential → C-engine
                    # fallback chain. Annotated once so mypy tracks a single
                    # type instead of inferring the parallel tuple shape.
                    page_chunks: list[Any] | None = None
                    if parallel_ok:
                        # P1-1: 페이지 범위 병렬 추출 (워커별 자체 핸들).
                        # 범위 실패·페이지 수 불일치 시 None → 순차 폴백
                        # (하이브리드 동등성 게이트).
                        def _range_progress(done: int, total: int) -> None:
                            emit_progress(
                                on_progress,
                                _extraction_progress_pct(done, total),
                                detail=f"Parallel range {done}/{total}",
                            )

                        par_merged, slow_ranges = await asyncio.to_thread(
                            _extract_markdown_parallel,
                            file_path,
                            total_pages,
                            extract_words=do_extract_words,
                            margins=target_margins,
                            table_strategy=table_strategy,
                            graphics_limit=PARSING_CONFIG.get("graphics_limit", 5000),
                            fontsize_limit=PARSING_CONFIG.get("fontsize_limit", 3),
                            ignore_code=PARSING_CONFIG.get("ignore_code", False),
                            write_images=PARSING_CONFIG.get("write_images", False),
                            on_range_done=_range_progress,
                        )
                        # P1-2: OCR 의심 범위 배지 — 느린 범위(OCR 프록시)가
                        # 있으면 상태 로그에 가시화한다.
                        if par_merged is not None:
                            page_chunks = par_merged
                        slow_list: list[int] = list(slow_ranges)
                        if slow_list:
                            SessionManager.add_status_log(
                                f"일부 구간 처리 지연 (OCR 의심 {len(slow_list)}개 범위) — "
                                "해당 구간 포함 인덱싱을 계속합니다.",
                                session_id=session_id,
                            )
                    if page_chunks is None:
                        if parallel_ok:
                            logger.info("[RAG] [PDF] 병렬 추출 폴백 — 순차 추출로 전환")
                        page_chunks = await asyncio.to_thread(
                            _extract_markdown_via_thread,
                            file_path,
                            extract_words=do_extract_words,
                            margins=target_margins,
                            table_strategy=table_strategy,
                            graphics_limit=PARSING_CONFIG.get("graphics_limit", 5000),
                            fontsize_limit=PARSING_CONFIG.get("fontsize_limit", 3),
                            ignore_code=PARSING_CONFIG.get("ignore_code", False),
                            write_images=PARSING_CONFIG.get("write_images", False),
                        )
                except Exception as second_error:
                    # 3차 시도: ONNXRuntimeError 등 예측 모델 라이브러리 충돌 시 폴백 안전 장치 가동
                    logger.warning(
                        f"[RAG] [PDF] PyMuPDF4LLM 최종 실패: {second_error}. "
                        "호환성이 우수한 표준 PyMuPDF(C-Engine) 텍스트 추출 모드로 안전하게 자동 전환합니다."
                    )
                    SessionManager.add_status_log(
                        "표준 텍스트 추출 모드로 전환하여 문서를 분석합니다...",
                        session_id=session_id,
                    )

                    # C-Engine 폴백 시 하이드레이션 모드에 따라 단어 좌표 추출 여부 결정
                    do_extract_words = HYDRATION_MODE != "none"
                    max_workers = min(total_pages, os.cpu_count() or 4) or 1
                    # C-Engine 폴백은 자체 리스트를 채운 뒤 accumulator에 넘긴다.
                    c_engine_chunks: list[Any] = [None] * total_pages
                    failed_pages: list[int] = []
                    with ThreadPoolExecutor(max_workers=max_workers) as executor:
                        future_to_idx = {
                            executor.submit(
                                _extract_page_c_engine,
                                file_path,
                                page_idx,
                                do_extract_words,
                            ): page_idx
                            for page_idx in range(total_pages)
                        }
                        # as_completed로 완료 순서와 무관하게 페이지 순서로 재조립
                        for completed, future in enumerate(
                            as_completed(future_to_idx), start=1
                        ):
                            page_idx = future_to_idx[future]
                            try:
                                c_engine_chunks[page_idx] = future.result()
                            except Exception as page_e:
                                logger.error(
                                    f"[RAG] [PDF] C-Engine 페이지 {page_idx + 1} 추출 실패: "
                                    f"{page_e}"
                                )
                                # C-Engine is the last fallback in the chain —
                                # no further extractor retries this page. Record
                                # the failure and fail the load below instead of
                                # substituting an empty placeholder page, which
                                # silently indexes a partial document as DONE.
                                failed_pages.append(page_idx)
                            # 진행률 콜백은 메인 스레드에서만 호출(스레드 안전).
                            # 완료 건수 기준이라 완료 순서와 무관하게 단조 증가한다.
                            emit_progress(
                                on_progress,
                                _extraction_progress_pct(completed, total_pages),
                                detail=f"Page {page_idx + 1}/{total_pages}",
                            )
                    if failed_pages:
                        failed_page_nums = sorted(p + 1 for p in failed_pages)
                        raise RuntimeError(
                            "C-Engine 페이지 추출 실패: "
                            f"{failed_page_nums} (총 {total_pages}페이지 중)"
                        ) from None
                    page_chunks = c_engine_chunks

                emit_progress(
                    on_progress,
                    _extraction_progress_pct(total_pages, total_pages),
                    detail="Text extraction complete",
                )

                docs: list[Document] = []
                current_section = "Cover / Overview"
                # [Phase C3] 좌표 캐시 저장을 배치화: 페이지별 순차 await 대신
                # 수집 후 gather 1회로 오버랩한다 (키가 페이지별 독립이라
                # 순서 무관, 실패는 save_coords 내부에서 흡수됨).
                pending_coords: list[tuple[int, list[Any]]] = []
                heavy_pages: list[int] = []

                for i, chunk in enumerate(page_chunks or []):
                    if isinstance(chunk, dict):
                        text = chunk.get("text", "")
                        metadata = get_doc_metadata(chunk)
                        page_num = metadata.get("page", i + 1)
                        toc_items = chunk.get("toc_items", [])
                    else:
                        text = str(chunk)
                        metadata = {}
                        page_num = i + 1
                        toc_items = []

                    _prev_section = current_section
                    if toc_items:
                        current_section = toc_items[-1][1]

                    # Split at mid-page headings (round-13/14 pins): body
                    # text before a heading belongs to the previous
                    # section, and text between two headings on one page
                    # belongs to the first heading — labelling the whole
                    # page with the last heading (or this page's first
                    # segment with the previous section) drops/mislabels
                    # body text and can lose it from retrieval.
                    _segments: list[tuple[str, str]] = [(text, current_section)]
                    if toc_items and text:
                        _heading_titles: dict[str, str] = {}
                        for _item in toc_items:
                            _title = ""
                            if isinstance(_item, dict):
                                _title = str(_item.get("title", "")).strip()
                            elif isinstance(_item, (list, tuple)) and len(_item) > 1:
                                _title = str(_item[1]).strip()
                            if _title:
                                _heading_titles[_title] = _title
                        _lines = text.split("\n")
                        _boundaries: list[tuple[int, str]] = [
                            (_idx, _heading_titles[_stripped])
                            for _idx, _line in enumerate(_lines)
                            if (_stripped := _line.strip().lstrip("#").strip())
                            in _heading_titles
                        ]
                        if _boundaries:
                            _segments = []
                            _seg_start = 0
                            _seg_section = (
                                _prev_section
                                if _boundaries[0][0] > 0
                                else _boundaries[0][1]
                            )
                            for _b_idx, _b_title in _boundaries:
                                _chunk_text = "\n".join(_lines[_seg_start:_b_idx])
                                if _chunk_text.strip():
                                    _segments.append((_chunk_text, _seg_section))
                                _seg_start = _b_idx
                                _seg_section = _b_title
                            _tail_text = "\n".join(_lines[_seg_start:])
                            if _tail_text.strip():
                                _segments.append((_tail_text, _seg_section))
                            if not _segments:
                                _segments = [(text, current_section)]

                    # 하이드레이션 모드에 따른 메타데이터 및 좌표 캐싱
                    has_coords = HYDRATION_MODE != "none"
                    bbox = None

                    # 단어 좌표가 추출된 경우 배치 저장용으로 수집
                    if isinstance(chunk, dict) and "words" in chunk and chunk["words"]:
                        pending_coords.append((page_num, chunk["words"]))

                    if HYDRATION_MODE == "precision_clip":
                        # [R2-06] 페이지 전체 rect 대신 실제 텍스트 영역(단어 bbox 합집합)으로
                        # bbox를 산출 — 헤더/푸터(마진) 영역을 제외해 캐시 미스 시
                        # 불필요한 전체 페이지 I/O를 줄입니다. 실질 하이라이트 정밀도는
                        # utils.py의 토큰 시퀀스 매칭이 담당합니다 (config 주석 참조).
                        raw_words = (
                            chunk.get("words", []) if isinstance(chunk, dict) else []
                        )
                        content_bbox = _words_bbox(raw_words)
                        if content_bbox is not None:
                            bbox = content_bbox
                        else:
                            page_rect = doc[page_num - 1].rect
                            bbox = [
                                page_rect.x0,
                                page_rect.y0,
                                page_rect.x1,
                                page_rect.y1,
                            ]

                    tables = chunk.get("tables", []) if isinstance(chunk, dict) else []
                    table_count = len(tables)
                    is_heavy = (
                        table_count >= 2
                        or len(text.strip()) < 50
                        or ("$$" in text or "\\[" in text or "\\(" in text)
                    )
                    if is_heavy:
                        heavy_pages.append(page_num)

                    for _seg_text, _seg_section in _segments:
                        docs.append(
                            Document(
                                page_content=_seg_text,
                                metadata={
                                    "source": file_name,
                                    "file_path": file_path,
                                    "file_hash": file_hash,
                                    "page": page_num,
                                    "total_pages": total_pages,
                                    "engine": f"pymupdf4llm-{HYDRATION_MODE}",
                                    "current_section": _seg_section,
                                    "has_coordinates": has_coords,
                                    "bbox": bbox,
                                    "has_tables": table_count > 0,
                                    "table_count": table_count,
                                    "chunk_index": len(docs),
                                    "needs_heavy_parse": bool(is_heavy),
                                    # [R2-04] 페이지 단위 추출 결과는 사전 분할 단위 —
                                    # split_documents가 과대 페이지만 하위 분할하고
                                    # 나머지를 재사용하도록 플래그를 세팅한다.
                                    "is_already_chunked": True,
                                },
                            )
                        )

            # context manager 종료로 doc.close() 자동 실행

            # [Phase C3] 수집된 좌표 일괄 저장 (순차 await N회 → gather 1회)
            if pending_coords:
                await asyncio.gather(
                    *(
                        coord_cache.save_coords(file_hash, page, words)
                        for page, words in pending_coords
                    )
                )

            # Phase 2 (router signal, 동작 변경 없음): 무거운 파서(Docling/Marker)가
            # 유리한 페이지를 식별해 로그만 남긴다.
            if heavy_pages:
                logger.info(
                    "[RAG] [PDF] heavy-parse 후보 %d/%d페이지 %s "
                    "(향후 Docling/Marker 라우팅 대상; 현재는 pymupdf4llm 유지)",
                    len(heavy_pages),
                    total_pages,
                    heavy_pages[:10],
                )
                SessionManager.add_status_log(
                    f"정밀 파싱 후보 {len(heavy_pages)}페이지 감지 — 기본 파서로 계속합니다.",
                    session_id=session_id,
                )

            SessionManager.add_status_log(
                f"문서 분석 완료: 총 {total_pages}페이지 ({len(docs)}개 섹션) 지식 확보",
                session_id=session_id,
            )
            op.tokens = sum(len(doc.page_content.split()) for doc in docs)
            return docs

        except Exception as e:
            logger.error(f"[RAG] [PDF] 추출 오류: {e}", exc_info=True)
            raise PDFProcessingError(
                message=str(e), details={"filename": file_name}
            ) from e
