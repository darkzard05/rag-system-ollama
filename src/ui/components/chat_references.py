"""참조 (페이지/doc 점프) 렌더 컴포넌트.

``chat.py`` (P3 분리)에서 이동한 참조 전용 렌더 함수들을 모아둔다:
- ``_handle_page_jump`` / ``_handle_doc_jump`` — 참조 페이지/doc 이동 콜백
- ``_render_references_content`` — 익스팬더 내 페이지/doc 점프 본문
- ``render_generation_expander`` — 답변 세부정보(메트릭/단계/참조) 통합 익스팬더

본 모듈은 ``chat.py``를 import하지 않는다 (순환 의존 방지). 이동한 함수가
사용하던 모듈 상수/로거가 없으므로 필요한 import만 새로 선언한다.
"""

import html
import itertools
import logging
import re
import time
from collections import OrderedDict
from typing import Any

import streamlit as st

from common.utils import doc_stable_id, fast_hash
from core.session import SessionManager
from ui.components.common import (
    as_list,
    coerce_page,
    get_doc_metadata,
    navigate_to_page,
    normalize_text_for_dedup,
)
from ui.strings import t

logger = logging.getLogger(__name__)

# Per-call unique key owner sequence for id-less legacy messages.
_NOID_KEY_SEQ = itertools.count()

__all__ = [
    "_handle_page_jump",
    "_render_references_content",
    "clear_reference_rows_cache",
    "is_ghost_state",
    "is_referenceable",
    "normalize_excerpt",
    "ordered_reference_entries",
    "ordered_reference_view",
    "render_generation_expander",
    "render_reference_list",
]


# [최적화] 행 요약 및 발췌 계산 캐시 (FIFO/LRU 256 슬롯)
_REFERENCE_ROWS_CACHE: OrderedDict[tuple[Any, ...], list[tuple[str, int]]] = (
    OrderedDict()
)
_MAX_REF_ROWS_CACHE_SIZE = 256


def clear_reference_rows_cache() -> None:
    """단위 테스트 및 세션 초기화용 캐시 초기화 함수."""
    _REFERENCE_ROWS_CACHE.clear()


_RE_LABEL_HEADER = re.compile(r"(?m)^\s*#{1,6}\s*")
_RE_LABEL_BULLET = re.compile(r"(?m)^\s*[-•·]\s+")
_RE_LABEL_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_RE_LABEL_BOLD = re.compile(r"\*\*(.+?)\*\*")
_RE_LABEL_UNDERLINE = re.compile(r"__(.+?)__")
_RE_LABEL_SPECIAL = re.compile(r"[*`~]")
_RE_LABEL_BRACKETS = re.compile(r"[\[\]]")
_RE_COLLAPSE_WS = re.compile(r"\s+")
_RE_TRAILING_DOTS = re.compile(r"[.…\s]+$")


def _strip_markdown_for_label(text: str) -> str:
    """행 라벨용 마크다운 걷어내기: 헤더 마커·불릿·표 파이프·강조·링크 정리.

    청크 원문 앞부분이 발췌원이므로 ``#``/``##`` 섹션 마커나 표 ``|`` 구분자가
    행에 그대로 노출된다(스크린샷 P1). 단어 내 단일 ``_``(snake_case 식별자
    보호)는 유지하고, 짝을 이루는 강조 마커만 제거한다.
    """
    cleaned = _RE_LABEL_HEADER.sub("", text)
    cleaned = _RE_LABEL_BULLET.sub("", cleaned)
    cleaned = cleaned.replace("![", "[")
    cleaned = _RE_LABEL_LINK.sub(r"\1", cleaned)
    cleaned = _RE_LABEL_BOLD.sub(r"\1", cleaned)
    cleaned = _RE_LABEL_UNDERLINE.sub(r"\1", cleaned)
    cleaned = _RE_LABEL_SPECIAL.sub("", cleaned)
    # bare 대괄호 제거: 행 라벨의 :blue[] 색 래퍼 파싱을 깨뜨리므로.
    cleaned = _RE_LABEL_BRACKETS.sub("", cleaned)
    return cleaned.replace("|", " ")


def normalize_excerpt(text: object, max_chars: int = 500) -> str:
    """호버용 발췌 정규화: 마크다운 정리 + strip + 공백 축소 + ~500자 절단.

    Streamlit ``help=`` 툴팁은 ``\\n\\n``에서 깨지므로(#13339) 모든 개행을
    제거해 단일 행으로 만든다. 배지/점프 버튼 렌더 경로가 공유한다.
    보이는 잘림은 익스팬더 행의 1줄 캡션에 위임하므로, 툴팁에는 실제 발췌를
    최대한 담는다 (CHI hover>click). ``render_reference_list`` 행 라벨도
    공유하므로 헤더/표 마커가 행에 노출되지 않는다.
    """
    if not isinstance(text, str):
        return ""
    collapsed = _RE_COLLAPSE_WS.sub(" ", _strip_markdown_for_label(text)).strip()
    if len(collapsed) > max_chars:
        # 절단 경계의 마침표 런을 접은 뒤 ...부여: 발췌원 trailing "..."와
        # 겹쳐 "...." 이중 말줄임이 되지 않도록 한다 (P5).
        cut = _RE_TRAILING_DOTS.sub("", collapsed[:max_chars].rstrip())
        return (cut if cut else collapsed[:max_chars].rstrip()) + "..."
    return collapsed


def _handle_page_jump(page: int | str) -> None:
    """인용 출처 클릭 시 해당 PDF 페이지로 이동하는 콜백."""
    target_page = _coerce_page(page)
    if target_page is None:
        return
    SessionManager.set(
        "pdf_target_page",
        {"page": target_page, "source": "manual", "ts": time.time()},
    )
    navigate_to_page(target_page)
    # 좌측 PDF 뷰어와 페이지 컨트롤이 즉시 갱신되므로 4초간 화면을 가리는 불필요한 토스트 제거


# Shared single source (ui.components.common); alias keeps call sites local.
_coerce_page = coerce_page


def render_reference_list(
    msg_id: str,
    documents: list[Any] | None,
    citations: list[dict[str, Any]] | None = None,
    max_rows: int = 5,
    excerpt_chars: int = 80,
) -> bool:
    """문서별 한 줄 요약 링크 목록: Reference 헤더 + 발췌/페이지 단일 행.

    인용이 있으면 ``ordered_reference_entries`` 순서를 사용해 행 번호를
    인라인 ``[n]`` 배지와 일치시키고, 없으면 문서 입력 순서(관련도 순)를
    사용한다. 문서별 최대 1행을 tertiary 버튼으로 렌더한다.
    라벨은 ``"{i}. :blue[{요약}] :gray[p.{N}]"`` 이며, CSS가 라벨
    ``<p>``를 flex로 만들어 발췌는 좌측(말줄임), 페이지는 우측 끝에 붙인다.
    내용은 파랑, 페이지는 회색으로 구분된다.

    발췌는 해당 문서의 citation ``text_span`` 우선, 없으면 ``page_content``
    앞부분이며 ``normalize_excerpt``로 공백 축소 + ``...`` 절단한다. 클릭은
    기존 ``_handle_page_jump`` 콜백 경로를 그대로 사용해
    ``pdf_target_page(manual)`` 토큰을 세팅한다 (P0 콜백 계약 유지).
    """
    documents = as_list(documents)
    citations = as_list(citations)
    if not documents and not citations:
        return False

    def _doc_text(doc: Any) -> str:
        content = getattr(doc, "page_content", None)
        if content is None and isinstance(doc, dict):
            content = doc.get("page_content")
        return content if isinstance(content, str) else ""

    # 인용 upsert는 길이가 같아도 내용이 바뀌므로 지문을 캐시 키에 포함한다.
    # Canonicalize key components: raw page/doc_id values can be unhashable
    # (list/dict) or alias 1 (True/1.0), which must not crash or false-hit.
    cit_sigs = tuple(
        (
            str(cit.get("doc_id")),
            # Type-tagged span (round-8 interrogate pin): int 12345 and
            # str "12345" must not alias to the same cache key.
            f"{type(cit.get('text_span')).__name__}:{cit.get('text_span') or ''}",
            _coerce_page(cit.get("page")),
        )
        for cit in citations or []
        if isinstance(cit, dict)
    )

    # The doc_id alone is not a safe cache key: an answer replacement reuses
    # the same msg_id and doc_id with a different page/content, and serving
    # the cached rows would label and jump to the previous document's page.
    def _doc_sig_id(d: Any) -> str:
        raw_id = get_doc_metadata(d).get("doc_id")
        return str(raw_id) if raw_id is not None else str(id(d))

    doc_sigs = tuple(
        (
            _doc_sig_id(d),
            str(get_doc_metadata(d).get("page")),
            fast_hash(_doc_text(d)),
        )
        for d in documents or []
    )
    cache_key = (
        msg_id,
        len(documents or []),
        doc_sigs,
        cit_sigs,
        max_rows,
        excerpt_chars,
    )

    if cache_key in _REFERENCE_ROWS_CACHE:
        _REFERENCE_ROWS_CACHE.move_to_end(cache_key)
        rows = _REFERENCE_ROWS_CACHE[cache_key]
    else:
        rows = []
        if cit_sigs:
            # 배지와 동일한 페이지 정렬·병합 결과를 행 순서로 재사용한다.
            for entry in ordered_reference_entries(documents or [], citations or []):
                excerpt = normalize_excerpt(entry["excerpt"], excerpt_chars)
                # An empty excerpt still renders a page-only jump button;
                # skipping it desyncs the rows from the citation count.
                rows.append((excerpt, entry["page"]))
        else:
            seen: set[str] = set()
            for doc in documents or []:
                sid = doc_stable_id(doc)
                if sid in seen:
                    continue
                seen.add(sid)
                excerpt = normalize_excerpt(_doc_text(doc), excerpt_chars)
                page = _coerce_page(get_doc_metadata(doc).get("page")) or 1
                rows.append((excerpt, page))

        _REFERENCE_ROWS_CACHE[cache_key] = rows
        if len(_REFERENCE_ROWS_CACHE) > _MAX_REF_ROWS_CACHE_SIZE:
            _REFERENCE_ROWS_CACHE.popitem(last=False)

    if not rows:
        return False
    # Legacy/id-less messages must not collide on the widget key
    # (round-3/4 interrogate pins): two msg_id=None messages — even with
    # identical references — raised StreamlitDuplicateElementKey. Id-less
    # messages get a per-call unique owner (buttons are stateless
    # callbacks, so key churn across reruns is harmless there).
    key_owner = (
        msg_id or f"noid-{next(_NOID_KEY_SEQ)}-{fast_hash(repr((doc_sigs, cit_sigs)))}"
    )
    st.markdown(f"**{t('ref_section_title')}**")
    visible_limit = max(1, max_rows)

    def _render_ref_row(idx: int, excerpt: str, page: Any) -> None:
        # 단일 버튼 라벨을 flex로 렌더한다(좌측 발췌 + 우측 페이지, R2 CSS).
        # 페이지수를 라벨의 별도 `:gray[...]` 스팬으로 두어, 긴 발췌가
        # 말줄임으로 잘려도 페이지 번호가 항상 우측 끝에 노출된다.
        st.button(
            f"{idx}. :blue[{excerpt}] :gray[p.{page}]"
            if excerpt
            else f"{idx}. :gray[p.{page}]",
            key=f"reflink_{key_owner}_{idx}_{page}",
            type="tertiary",
            width="stretch",
            on_click=_handle_page_jump,
            args=(page,),
            help=t("ref_jump_help").format(page=page),
        )

    for idx, (excerpt, page) in enumerate(rows[:visible_limit], start=1):
        _render_ref_row(idx, excerpt, page)

    overflow = rows[visible_limit:]
    if overflow:
        # 5행을 넘는 인용은 접힌 익스팬더로 노출한다 (조용한 절단 방지).
        with st.expander(t("ref_show_more").format(n=len(overflow))):
            for idx, (excerpt, page) in enumerate(overflow, start=visible_limit + 1):
                _render_ref_row(idx, excerpt, page)
    return True


# Shared single source (ui.components.common); alias keeps call sites local.
_normalize_text_for_dedup = normalize_text_for_dedup


def is_ghost_state(
    documents: list[Any] | None,
    citations: list[dict[str, Any]] | None,
) -> bool:
    """Ghost 조건: sources 문서 도착 + 인용 미도착 (스켈레톤 선행 렌더)."""
    return bool(as_list(documents)) and not as_list(citations)


def is_referenceable(citation: Any) -> bool:
    """``citations`` 리스트 항목이 실제 인용인지 판정하는 단일 소스.

    참조 행 렌더(``ordered_reference_view``)와 상태 줄 카운트
    (``chat._final_status_line`` / 라이브 ``_on_aux``)가 동일 판정을 공유한다:
    dict이면서 ``doc_id``가 있으면 인용으로 간주하고, 그 외(``{}` placeholder
    hole, 비-dict, doc_id 없음)는 행에도 카운트에도 포함하지 않는다. gapped
    ``citations_add`` 가 병합에서 남긴 hole 가 카운트를 부풀리지 않게 하는 것이
    핵심이다 (round-12/13 slot-preservation pin과 함께).
    """
    return isinstance(citation, dict) and citation.get("doc_id") is not None


def ordered_reference_view(
    documents: list[Any] | None,
    citations: list[dict[str, Any]] | None,
) -> tuple[list[dict[str, Any]], dict[int, str]]:
    """참조 순서·발췌의 단일 소스 (익스팬더 행 + 배지 + 프리패치 플랜 공유).

    페이지 번호(target_p) 및 대표 섹션 기준 그룹화, Branch-D 텍스트
    dedup(동일 정규화 텍스트는 최소 페이지만 유지, 가장 구체적인 섹션명
    보존), 페이지 오름차순 정렬을 수행한다. 인용이 없고 문서만 있으면
    섹션·페이지 기준 폴백 인용을 만든다.

    반환은 ``(entries, page_to_excerpt)`` 튜플이다:

    - ``entries``: ``[{"page", "section", "sid", "excerpt"}]`` — 익스팬더 행과
      말미 배지가 공유하는 페이지 오름차순 행 목록.
    - ``page_to_excerpt``: ``{page: 첫 원문 발췌}`` — Branch-D dedup으로
      병합돼 행에서 제외된 페이지도 포함해 ``ReferencePlan.page_to_excerpt``
      와 정확히 동일한 값을 만든다.

    순수 함수다(Streamlit 호출 없음 — 단위 테스트 직접 검증 가능).
    """
    # Boundary normalization: a scalar payload (citations=1 from a corrupt
    # persisted message) degrades to empty instead of crashing iteration.
    docs_list = as_list(documents)
    citations_list = as_list(citations)
    # 1. 인용 데이터 수집
    doc_citations = [c for c in citations_list if is_referenceable(c)]
    if not doc_citations and docs_list:
        seen_keys = set()
        fallback_citations = []
        for d in docs_list:
            meta = get_doc_metadata(d)
            raw_sec = meta.get("current_section", "문서 본문")
            sec = raw_sec if isinstance(raw_sec, str) else "문서 본문"
            page = _coerce_page(meta.get("page")) or 1
            key = (sec, page)
            if key not in seen_keys:
                seen_keys.add(key)
                fallback_citations.append(
                    {"doc_id": doc_stable_id(d), "section": sec, "page": page}
                )
        doc_citations = fallback_citations

    if not doc_citations:
        return [], {}

    # 2. 문서 메타데이터·텍스트·원문 매핑을 단일 패스(Single-Pass)로 통합 구축
    doc_page_map: dict[str, int] = {}
    doc_text_map: dict[str, str] = {}
    doc_raw_map: dict[str, str] = {}

    for d in docs_list:
        sid = doc_stable_id(d)
        coerced_doc_page = _coerce_page(get_doc_metadata(d).get("page"))
        if coerced_doc_page is not None:
            doc_page_map[sid] = coerced_doc_page

        if sid not in doc_raw_map:
            content = getattr(d, "page_content", None)
            if content is None and isinstance(d, dict):
                content = d.get("page_content")
            raw_text = content if isinstance(content, str) else ""
            doc_raw_map[sid] = raw_text
            doc_text_map[sid] = _normalize_text_for_dedup(raw_text)

    # 3. 페이지 번호(target_p) 및 대표 섹션 기준 그룹화 (중복 버튼 방지)
    # Branch-D: 동일 정규화 텍스트가 여러 페이지에 나타나면 최소 페이지만
    # 유지하고, 병합 시 가장 구체적인(긴) 섹션명을 보존한다.
    page_to_refs: dict[int, dict[str, Any]] = {}
    page_to_excerpt: dict[int, str] = {}
    fallback_excerpt_pages: set[int] = set()
    seen_text_hashes: dict[str, int] = {}
    targets: list[tuple[int, dict[str, Any]]] = []
    for cit in doc_citations:
        sid = str(cit.get("doc_id"))
        # One page coercion for label and jump target alike: an invalid
        # citation page falls back to the document page (then 1) instead
        # of silently dropping the reference or labelling a page the
        # button will not open.
        target_p = _coerce_page(cit.get("page")) or doc_page_map.get(sid) or 1
        targets.append((target_p, cit))
    targets.sort(key=lambda item: item[0])
    for target_p, cit in targets:
        sid = str(cit.get("doc_id"))

        # 1) 의미 없는 플레이스홀더 섹션명을 빈 문자열("")로 정규화
        raw_section = cit.get("section")
        raw_sec = raw_section.strip() if isinstance(raw_section, str) else ""
        is_generic = not raw_sec or raw_sec.lower() in [
            "general content",
            "none",
            "?",
            "문서 본문",
            "일반 본문",
        ]
        clean_sec = (
            ""
            if is_generic
            else re.sub(
                r"[\(\[]\s*p(?:age)?\.?\s*\d+\s*[\)\]]",
                "",
                raw_sec,
                flags=re.IGNORECASE,
            ).strip()
        )

        span = cit.get("text_span")
        has_grounded_span = isinstance(span, str) and bool(span.strip())
        norm = _normalize_text_for_dedup(span) if span else doc_text_map.get(sid, "")
        span_raw = span if has_grounded_span else doc_raw_map.get(sid, "")
        if span_raw and (
            target_p not in page_to_excerpt
            or (has_grounded_span and target_p in fallback_excerpt_pages)
        ):
            page_to_excerpt[target_p] = span_raw
            if has_grounded_span:
                fallback_excerpt_pages.discard(target_p)
            else:
                fallback_excerpt_pages.add(target_p)
        if norm:
            text_hash = fast_hash(norm)
            if text_hash in seen_text_hashes:
                kept = seen_text_hashes[text_hash]
                prev_sec = page_to_refs[kept]["section"]
                cand_sec = clean_sec or raw_sec
                if cand_sec and len(cand_sec) > len(prev_sec):
                    page_to_refs[kept]["section"] = cand_sec
                continue
            seen_text_hashes[text_hash] = target_p

        if target_p not in page_to_refs:
            page_to_refs[target_p] = {"sid": sid, "section": clean_sec}
        elif not page_to_refs[target_p]["section"] and clean_sec:
            # 더 구체적인 실제 섹션명이 있는 경우에만 갱신
            page_to_refs[target_p]["section"] = clean_sec

    # 4. 페이지 번호 오름차순 정렬
    entries = [
        {
            "page": page_num,
            "section": page_to_refs[page_num]["section"],
            "sid": page_to_refs[page_num]["sid"],
            "excerpt": page_to_excerpt.get(page_num, ""),
        }
        for page_num in sorted(page_to_refs.keys())
    ]
    return entries, page_to_excerpt


def ordered_reference_entries(
    documents: list[Any] | None,
    citations: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """인용 행의 순서 단일 소스 (익스팬더 행 + 말미 배지가 공유).

    ``ordered_reference_view`` 가 계산한 ``entries`` 만 반환하는 얇은 래퍼다.
    """
    return ordered_reference_view(documents, citations)[0]


def _render_references_content(
    msg_id: str,
    documents: list[Any] | None,
    citations: list[dict[str, Any]] | None = None,
    generating: bool = False,
    show_caption: bool = True,
) -> bool:
    documents = as_list(documents)
    citations = as_list(citations)
    _t_recompute = time.perf_counter()
    _n_recompute_docs = len(documents)
    _n_recompute_cits = len(citations)

    def _log_recompute() -> None:
        logger.info(
            "[PERF] recompute took %.3fs (%d docs, %d citations)",
            time.perf_counter() - _t_recompute,
            _n_recompute_docs,
            _n_recompute_cits,
        )

    # Ghost 스켈레톤: 생성 중 + 문서 도착 + 인용 미도착이면 위젯 없는
    # 플레이스홀더 행을 선행 렌더한다. 최종 렌더가 동일 msg_id 키로
    # 1:1 교체하므로 중복되지 않고, 인용이 바뀌면(위 조건 불충족) 즉시
    # 실경로로 전환되어 스테일 고스트가 남지 않는다. 실경로는 아래 그대로.
    if generating and is_ghost_state(documents, citations):
        for doc in documents or []:
            page = _coerce_page(get_doc_metadata(doc).get("page")) or 1
            st.markdown(
                f'<div data-ghost="true" data-msg-id="{html.escape(msg_id)}">'
                f"{html.escape(t('ref_ghost_searching').format(page=page))}</div>",
                unsafe_allow_html=True,
            )
        logger.info(
            "[GHOST] ghost rendered msg_id=%s (%d docs)",
            msg_id,
            _n_recompute_docs,
        )
        _log_recompute()
        return True

    rendered = False
    if not documents and not citations:
        _log_recompute()
        return rendered

    # 순서 단일 소스: 배지 번호와 익스팬더 행이 같은 entries를 공유한다.
    entries = ordered_reference_entries(documents, citations)
    if not entries:
        _log_recompute()
        return False

    # Id-less messages get a per-call unique key owner (round-5 pin):
    # pop_doc keys otherwise collide across identical legacy messages.
    key_owner = msg_id or f"noid-{next(_NOID_KEY_SEQ)}"

    # 5. UI 렌더링 (단일 페이지당 1개의 정제된 버튼 배치)
    for idx, entry in enumerate(entries):
        page_num = entry["page"]
        sec_title = entry["section"]
        sid = entry["sid"]

        # 유의미한 섹션명이 존재할 때만 결합, 없을 때는 "p.X"로 단일화하여 중복 수식어 제거
        label = f"{sec_title} · p.{page_num}" if sec_title else f"p.{page_num}"

        if generating:
            # 생성 중 인용은 위젯 없이 렌더한다: 타임라인 본문과 aux
            # 익스팬더가 같은 턴을 동시에 렌더하므로, 버튼(안정 키든 자동
            # 키든)은 StreamlitDuplicateElement(Key|Id)로 스트리밍을 즉시
            # 깨뜨린다. span은 위젯 identity가 없어 안전하고, 버튼 크롬이
            # 없어 클릭 가능처럼 보이지도 않는다. 발췌는 텍스트로 함께 두어
            # 스크린리더/Ctrl+F 접근을 유지한다 (위젯이 아니라 중복 위험 없음).
            excerpt_inline = normalize_excerpt(entry["excerpt"], 200)
            st.markdown(
                f'{idx + 1}. <span data-doc-id="{html.escape(sid)}">'
                f"{html.escape(label)}</span>"
                + (f" — {html.escape(excerpt_inline)}" if excerpt_inline else ""),
                unsafe_allow_html=True,
            )
        else:
            excerpt = normalize_excerpt(entry["excerpt"])
            base_help = t("ref_jump_help").format(page=page_num)
            st.button(
                f"{label}",
                key=f"pop_doc_{key_owner}_{page_num}_{idx}",
                width="stretch",
                on_click=_handle_page_jump,
                args=(page_num,),
                help=f"{base_help} — {excerpt}" if excerpt else base_help,
            )
            if excerpt and show_caption:
                st.caption(excerpt)
    _log_recompute()
    return True


# [수정 후: src/ui/components/chat_references.py]
def render_generation_expander(
    msg: dict[str, Any],
    *,
    expanded: bool,
    generating: bool,
    status_text: str = "Answer generation",
) -> None:
    documents = as_list(msg.get("documents"))
    citations = as_list(msg.get("citations"))
    thought = (msg.get("thought") or "").strip()
    msg_id = msg.get("msg_id") or ""
    has_references = bool(documents or citations)

    if not thought and not has_references:
        return

    both_present = bool(has_references and thought)

    # 상단 익스팬더 제목 결정
    if both_present:
        expander_title = t("expander_sources_reasoning")  # "출처 및 추론 과정"
    elif has_references:
        expander_title = t("expander_sources_only")  # "인용 출처"
    else:
        expander_title = t("expander_reasoning_only")  # "사고 과정"

    auto_expand = expanded or (generating and bool(thought))

    with st.expander(
        expander_title,
        expanded=auto_expand,
        key=(f"gen_exp_{msg_id}" if msg_id and not generating else None),
    ):
        # 1. 사고 과정 본문 (인용구 인용 스타일로 표기하므로 중복 캡션 제거)
        if thought:
            st.markdown(
                "\n".join(f"> {line}" for line in thought.splitlines())
                if "\n" in thought
                else f"> {thought}"
            )

        # 2. 두 영역이 모두 있을 때만 경계 구분선 추가
        if both_present:
            st.divider()

        # 3. 출처 버튼 목록 렌더링. 완료 메시지는 발췌 캡션을 함께 보여
        # 스크린리더/Ctrl+F 접근을 유지하고, 생성 중에는 캡션을 생략해
        # 스트리밍 본문과의 중복을 피한다.
        if has_references:
            _render_references_content(
                msg_id,
                documents,
                citations=citations,
                generating=generating,
                show_caption=not generating,
            )
