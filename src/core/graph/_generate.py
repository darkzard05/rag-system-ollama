"""최종 답변 생성 LangGraph 노드와 컨텍스트 구성 헬퍼 모듈.

``graph_builder.py`` 에서 추출됨 (graph-builder split plan Step 5, pure move);
``graph_builder.py`` 는 하위 호환을 위해 이 이름을 re-export 한다.
"""

import asyncio
import contextlib
import json
import logging
import re
import threading
import time
from concurrent.futures import Future
from typing import Any

from langchain_core.callbacks.manager import adispatch_custom_event
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import StreamWriter
from pydantic import ValidationError

from api.schemas import AnswerStructure, Citation, GraphState
from common.async_worker import AsyncWorker
from common.citations_add import normalize_citations_add
from common.config import (
    ANALYSIS_PROTOCOL,
    DEFAULT_OLLAMA_MODEL,
    GENERATE_PROMPT_CONFIG,
    GENERATION_VALIDATION_CONFIG,
    OLLAMA_NUM_CTX,
    OLLAMA_NUM_PREDICT,
    OLLAMA_TEMPERATURE,
    OLLAMA_TOP_P,
    PROMPT_TEMPLATES_CONFIG,
    QUERY_CACHE_ENABLED,
    QUERY_CACHE_MIN_CONF,
    QUERY_CACHE_TTL,
    TOKEN_ESTIMATION_PROXY,
)
from common.exceptions import CoordCacheReadError
from common.query_signals import is_term_lookup_query
from common.ranking import safe_score
from common.utils import coerce_citation_mapping, count_tokens_rough, strict_page_int
from core.graph._graph_core import (
    _QUERY_CACHE_VALUE_VERSION,
    _coerce_chunk_content,
    _config_file_hash,
    _dispatch_event,
    _doc_stable_id,
    _emit_query_timing,
    _ensure_query_cache_embedder,
    _enter_stage,
    _extract_partial_answer,
    _get_session_id,
    _query_cache_key,
    _recover_citations,
    _sanitize_channel_value,
    _stage_timing_var,
    _strip_json_fence,
    _valid_enriched_citations,
    get_state_attr,
    loads_with_repair,
    query_cache_embedder,
    query_cache_model,
)
from core.graph._partial_citations import PartialCitationScanner
from core.graph._speculative_gen import (
    _adopt_speculative_generate,
    _spec_fingerprint,
)
from core.model_identity import model_identity
from core.model_loader import ModelManager, bind_inference
from core.resource_manager import get_resource_manager
from core.session import SessionManager
from services.monitoring.performance_monitor import OperationType
from services.optimization.caching_optimizer import get_cache_manager

logger = logging.getLogger(__name__)

# 쿼리 응답 캐시 저장값 구조: {"response": str, "confidence": float, "version": str}
# 버전 상수는 _graph_core 단일 진원 (읽기 경로와 공유). 하위 호환을 위해
# 이 모듈 네임스페이스에서도 동일한 이름으로 접근 가능하다 (import).
# SemanticCache.get()은 내부 유사도 임계값을 통과한 entry.value(저장값) 또는 None만 반환하며,
# 유사도 점수나 히트 객체를 노출하지 않으므로 신뢰도는 저장 시 함께 직렬화한다.

# P-OPT: 스트리밍 합침 임계값 — response_chunk dispatch 빈도를 낮춘다.
# 첫 content 토큰은 항상 즉시 전송하므로 TTFT는 보존된다.
_RESPONSE_COALESCE_CHUNKS = 4
_RESPONSE_COALESCE_CHARS = 32


def _log_cache_set_done(task: Future[Any] | asyncio.Task[None], *, msg_id: str) -> None:
    """Fire-and-forget 완료 콜백: 예외를 소비·기록하고 재발생시키지 않는다."""
    if task.cancelled():
        logger.warning("[RAG] [CACHE] 백그라운드 저장 취소됨 msg_id=%s", msg_id)
        return
    exc = task.exception()
    if exc is not None:
        logger.warning("[RAG] [CACHE] 저장 실패 — 무시 msg_id=%s: %s", msg_id, exc)


async def _cache_set_worker(
    *,
    key: str,
    value: dict[str, Any],
    ttl_seconds: int,
    query_embedding: list[float] | None = None,
) -> None:
    """백그라운드 캐시 쓰기: 임베더 준비 + set (실패는 호출자 콜백이 기록).

    [최적화-01] ``query_embedding`` 이 주어지면 세맨틱 저장 시 재임베딩을
    생략한다. 조회 경로가 주입한 것과 동일한 순수 쿼리 벡터를 사용해야
    저장/조회 임베딩 텍스트가 일치해 세맨틱 히트가 일관된다.
    """
    await _ensure_query_cache_embedder()
    await get_cache_manager().set(
        key,
        value,
        ttl_seconds=ttl_seconds,
        use_semantic=True,
        persist_to_disk=False,
        query_embedding=query_embedding,
    )


def _run_cache_worker_sync(
    *,
    key: str,
    value: dict[str, Any],
    ttl_seconds: int,
    msg_id: str,
    query_embedding: list[float] | None = None,
) -> None:
    """실행 중 루프가 없을 때의 폴백: 데몬 스레드의 일회성 루프로 쓰기."""
    try:
        asyncio.run(
            _cache_set_worker(
                key=key,
                value=value,
                ttl_seconds=ttl_seconds,
                query_embedding=query_embedding,
            )
        )
    except (OSError, RuntimeError) as exc:
        logger.warning("[RAG] [CACHE] 저장 실패 — 무시 msg_id=%s: %s", msg_id, exc)


def _schedule_query_cache_set(
    *,
    query: str,
    response: str,
    confidence: float,
    file_hash: str,
    msg_id: str = "",
    query_embedding: list[float] | None = None,
    model: str | None = None,
    embedder: str | None = None,
    citations: list[dict[str, Any]] | None = None,
) -> bool:
    """쿼리 캐시 쓰기를 크리티컬 패스 밖으로 예약한다. 예약되면 True.

    게이트는 모듈의 ``QUERY_CACHE_ENABLED`` (기본 False, 호출 시점 판독)에만
    의존한다: 비활성화면 스레드 생성·임베더 준비·캐시 접근 없이 즉시 False를
    반환해 오버헤드가 0이다. 신뢰도 미달·빈 쿼리·file_hash 없음도 예약하지
    않는다. UI 턴 id는 그래프까지 전달되지 않으므로 로그 상관 id는 호출자가 준다.
    """
    if not QUERY_CACHE_ENABLED:
        return False
    if not query or not file_hash:
        return False
    # NaN confidence must not slip past the threshold comparison (all NaN
    # comparisons are False) and poison the cache with an invalid value.
    conf = safe_score(confidence)
    if conf < float(QUERY_CACHE_MIN_CONF):
        return False
    key = _query_cache_key(file_hash, query, model, embedder)
    value = {
        "response": response,
        "confidence": conf,
        "version": _QUERY_CACHE_VALUE_VERSION,
        # 캐시 히트에서 인용을 재생할 수 있도록 원본 인용을 함께 보관한다.
        "citations": list(citations or []),
    }
    ttl_seconds = int(QUERY_CACHE_TTL)
    tag = msg_id or "-"
    worker_kwargs: dict[str, Any] = {
        "key": key,
        "value": value,
        "ttl_seconds": ttl_seconds,
        "query_embedding": query_embedding,
    }
    # st.write_stream이 만든 임시 이벤트 루프는 스트림 종료 시 닫힌다. 그 루프에
    # create_task로 예약한 쓰기는 완료 전에 파기되어 캐시가 영구히 비어 있다.
    # 프로세스 수명의 전용 워커 루프에 제출해 루프 종료와 무관하게 완료시킨다.
    try:
        future = AsyncWorker().submit(_cache_set_worker(**worker_kwargs))
    except RuntimeError:
        thread = threading.Thread(
            target=_run_cache_worker_sync,
            kwargs={**worker_kwargs, "msg_id": tag},
            daemon=True,
            name=f"query-cache-set-{tag}",
        )
        thread.start()
        logger.info("[PERF] cache-set scheduled (thread) msg_id=%s", tag)
        return True
    future.add_done_callback(lambda f: _log_cache_set_done(f, msg_id=tag))
    logger.info("[PERF] cache-set scheduled msg_id=%s (dedicated worker)", tag)
    return True


def _normalize_doc_text(text: str) -> str:
    """Compare-normalize chunk text: strip + collapse all whitespace runs."""
    return " ".join(text.split())


def _deduplicate_docs(docs: list[Document]) -> list[Document]:
    """Drop chunks with identical normalized text, keeping first occurrence.

    Same-section chunks retrieved from distinct pages often carry the same
    sentence; without this the LLM echoes the repeated claim (~4x raw-side
    repetition). Order-preserving, O(n).
    """
    seen: set[str] = set()
    unique: list[Document] = []
    for d in docs:
        content = d.page_content if isinstance(d.page_content, str) else ""
        key = _normalize_doc_text(content)
        if key in seen:
            continue
        seen.add(key)
        unique.append(d)
    return unique


def _decide_one_based(numeric_ids: list[int], doc_count: int) -> bool:
    """1-based 숫자 id 부분집합 판정 (최종 정규화와 스트리밍이 공유).

    A lone positive id is ambiguous (legacy 0-based callers emit [1] for the
    second doc), so keep the old full-range rule and only extend it to
    multi-id partial 1..N runs, which small models emit when they cite a
    subset of the retrieved documents. Ids outside the plausible range
    (``0..doc_count``) are dropped by the caller anyway, so they must not
    poison the decision for the ids that remain.
    """
    plausible = [i for i in numeric_ids if 0 <= i <= doc_count]
    return (
        bool(plausible)
        and min(plausible) >= 1
        and (
            max(plausible) == doc_count
            # Partial 1-based runs start at 1 (round-9 interrogate pin):
            # boundary-free subsets (min>1, max<N) are indistinguishable
            # from the 0-based prompt convention and must not shift.
            or (min(plausible) == 1 and len(plausible) >= 2)
        )
    )


def _safe_digit_id(raw: str) -> int | None:
    """Parse an ASCII digit-string id without the int-conversion digit cap.

    Python rejects ``int()`` on strings longer than 4300 digits, so a
    hallucinated 5000-digit id crashed the whole generate pass. Leading
    zeros carry no value; beyond 18 significant digits the id cannot index
    any real document list, so it parses as unmappable (``None``).
    """
    digits = raw.lstrip("0") or "0"
    if len(digits) > 18:
        return None
    return int(digits)


def _numeric_citation_id(cit: Any, valid_ids: set[str]) -> int | None:
    """Numeric id of a citation after the same coercion the final path applies.

    Alias keys (``id``/``doc`` ...) and mapping form (``{"doc:<id>": ...}``)
    must count here exactly as they do in ``_normalize_citations``; reading
    only the raw ``doc_id`` key made the streaming 1-based decision disagree
    with the final mapping for those shapes.
    """
    coerced = coerce_citation_mapping(cit)
    raw = (
        coerced.get("doc_id")
        if isinstance(coerced, dict)
        else getattr(coerced, "doc_id", None)
    )
    if isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw
    if isinstance(raw, str) and raw.isascii() and raw.isdigit():
        if raw in valid_ids:
            return None
        return _safe_digit_id(raw)
    return None


def _normalize_citations(
    citations: list[Any], docs: list[Document], *, one_based: bool | None = None
) -> list[Any]:
    """구조화 citations[]를 docs 멤버십 기준으로 정규화·검증한다.

    - int / 숫자 문자열(0-based 인덱스)은 위치가 아닌 stable_id로 매핑해
      UI 조회(`span_by_doc.get(sid)`)와 일치시킨다 (프롬프트 0-based 지시와
      실제 hash 렌더 간 규격 붕괴 보정).
    - hash 문자열은 docs stable_id 집합에 속할 때만 유지한다.
    - 범위를 벗어난 int / 알 수 없는 hash(환각)는 드롭하고 경고를 남긴다.
      text_span 진위(원문 부분문자열) 검사는 paraphrase 허용 정책상 수행하지
      않는다 — doc_id 멤버십이 fail-closed 경계이다.
    """
    if not citations or not docs:
        return []

    doc_ids = [_doc_stable_id(d) for d in docs]
    valid_ids = set(doc_ids)
    doc_count = len(doc_ids)
    # Small models sometimes emit 1-based indices instead of the copied hash
    # token. Shift only when every numeric id is in 1..N — a 0-based set keeps
    # its existing mapping.
    numeric_ids = [
        numeric_id
        for cit in citations
        if (numeric_id := _numeric_citation_id(cit, valid_ids)) is not None
    ]
    # Streaming passes a forced decision computed from the ids seen so far
    # in the pass; the final normalization decides from the complete list.
    if one_based is None:
        one_based = _decide_one_based(numeric_ids, doc_count)
    normalized: list[Any] = []
    dropped_ids: list[Any] = []

    for cit in citations:
        # 소형 모델의 스키마 이탈({"doc:<id>": "<anchor>"}, "doc:<id>" 값 등)을
        # 멤버십 검증 전에 정상 형태로 복원한다.
        cit = coerce_citation_mapping(cit)
        raw_id = (
            getattr(cit, "doc_id", None)
            if not isinstance(cit, dict)
            else cit.get("doc_id")
        )
        mapped: str | None = None

        if isinstance(raw_id, int) and not isinstance(raw_id, bool):
            index = raw_id - 1 if one_based else raw_id
            if 0 <= index < doc_count:
                mapped = doc_ids[index]
        elif isinstance(raw_id, str):
            if raw_id.isascii() and raw_id.isdigit() and raw_id not in valid_ids:
                parsed = _safe_digit_id(raw_id)
                if parsed is not None:
                    index = parsed - 1 if one_based else parsed
                    if 0 <= index < doc_count:
                        mapped = doc_ids[index]
            # 숫자 문자열이면서 hash 집합에도 있으면 hash 우선 (충돌 방지).
            if raw_id in valid_ids:
                mapped = raw_id

        if mapped is None:
            dropped_ids.append(raw_id)
            continue

        try:
            copier = getattr(cit, "model_copy", None)
            if callable(copier):
                normalized.append(copier(update={"doc_id": mapped}))
            elif isinstance(cit, dict):
                normalized.append({**cit, "doc_id": mapped})
            else:
                normalized.append(cit)
        except Exception:
            logger.warning("[RAG] [GENERATE] 인용 정규화 실패 — 원본 유지: %r", raw_id)
            normalized.append(cit)
    if dropped_ids:
        # 인용 1건당 1줄씩 찍히던 경고를 호출당 1줄로 합쳐 로그 폭주를 막는다.
        logger.warning(
            "[RAG] [GENERATE] 알 수 없는 인용 doc_id %d건 드롭 (환각 차단): %s",
            len(dropped_ids),
            dropped_ids[:5],
        )
    return normalized


def _stream_citation_numeric_id(obj: Any, valid_ids: set[str]) -> int | None:
    """스트리밍 항목의 숫자 doc_id를 꺼낸다 (``_normalize_citations`` 판정과 동일).

    공용 추출기를 그대로 위임한다 — 별칭/매핑형 coercion과 안전한 숫자
    변환까지 최종 정규화와 같은 기준을 써야 스트리밍 판정이 어긋나지 않는다.
    """
    return _numeric_citation_id(obj, valid_ids)


def _filter_stream_cite_items(
    items: list[Any], docs: list[Document] | None, *, one_based: bool | None = None
) -> list[Any]:
    """스트리밍 인용 페이로드용 fail-closed 필터 (`_normalize_citations` 재사용).

    `docs`가 주어지면 멤버십 검증·int→stable 매핑을 적용하고 미검증을
    드롭한다. `docs=[]`는 유효 문서가 없다는 명시적 신호이므로 전부 드롭한다.
    `docs is None`이면(레거시 직접 호출·호환 경로) 원본을 그대로 반환한다 —
    최종 `generate()` 정규화가 authoritative 경계로 남는다.
    """
    if not items:
        return []
    if docs is None:
        return list(items)
    kept = _normalize_citations(list(items), docs, one_based=one_based)
    dropped = len(items) - len(kept)
    if dropped:
        logger.debug(
            "[RAG] [GENERATE] 스트리밍 인용 %d건 드롭 (미검증 doc_id)", dropped
        )
    return kept


_SENTENCE_ABBREVIATIONS = frozenset(
    {
        "al",
        "approx",
        "dept",
        "dr",
        "ed",
        "eds",
        "eg",
        "e.g",
        "est",
        "et",
        "fig",
        "ie",
        "i.e",
        "mr",
        "mrs",
        "ms",
        "no",
        "pp",
        "prof",
        "uk",
        "us",
        "vs",
    }
)
_WORD_TOKEN_CLEAN_RE = re.compile(r"[^\w]|_")
_MARKUP_GLUE_RE = re.compile(r"<[^>]*>|\*\*|[|]")
_ARTIFACT_START_RE = re.compile(r"\*\*|[|]|</?[a-zA-Z][^>]*>")
# An expanded sentence longer than this is treated as an unbounded run
# (missing terminators), so the verbatim anchor slice is kept instead.
_MAX_CITATION_SPAN_CHARS = 500


def _normalized_tokens(text: str) -> list[str]:
    """Lowercase word tokens with punctuation stripped (mirrors the PDF
    word-coordinate normalization in ``common.utils._build_line_boxes``).

    Markup glue (``<br>``, ``**``, ``|``) is split into spaces first so
    table/emphasis artifacts do not glue neighboring words into one token.
    """
    return [
        token
        for word in _MARKUP_GLUE_RE.sub(" ", text).split()
        if (token := _WORD_TOKEN_CLEAN_RE.sub("", word.lower()))
    ]


def _is_sentence_terminal(content: str, idx: int) -> bool:
    """Whether the ``.!?`` char at ``idx`` ends a sentence.

    A ``.`` is not a terminal when it is a decimal point (``2.7``), an
    abbreviation (``et al.``, ``Fig.``), or part of an initialism
    (``U.S.``) — those dots must not cut the citation span in half.
    """
    if content[idx] != ".":
        return True
    if (
        idx > 0
        and idx + 1 < len(content)
        and content[idx - 1].isdigit()
        and content[idx + 1].isdigit()
    ):
        return False
    prev_tokens = content[:idx].rstrip().rsplit(None, 1)
    if not prev_tokens:
        return True
    prev = _WORD_TOKEN_CLEAN_RE.sub("", prev_tokens[-1].lower())
    if prev in _SENTENCE_ABBREVIATIONS:
        return False
    return not (len(prev) == 1 and prev.isalpha())


def _sentence_bounds(content: str, start: int, end: int) -> tuple[int, int]:
    """Expand ``[start, end)`` to the sentence that contains it."""
    left = 0
    i = start - 1
    while i >= 0:
        ch = content[i]
        if ch == "\n" or (ch in ".!?" and _is_sentence_terminal(content, i)):
            left = i + 1
            break
        i -= 1
    right = len(content)
    j = end
    while j < len(content):
        ch = content[j]
        if ch == "\n":
            right = j
            break
        if ch in ".!?" and _is_sentence_terminal(content, j):
            right = j + 1
            while right < len(content) and content[right] in "\"'”’)]":
                right += 1
            break
        j += 1
    return left, right


def _sentence_segments(content: str) -> list[str]:
    """Split chunk text into sentence segments (terminators kept)."""
    segments: list[str] = []
    start = 0
    i = 0
    while i < len(content):
        ch = content[i]
        if ch == "\n" or (ch in ".!?" and _is_sentence_terminal(content, i)):
            seg = (
                content[start:i].strip()
                if ch == "\n"
                else content[start : i + 1].strip()
            )
            if seg:
                segments.append(seg)
            start = i + 1
        i += 1
    tail = content[start:].strip()
    if tail:
        segments.append(tail)
    return segments


def _resolve_text_span(anchor: str, content: str) -> str:
    """Map a model-supplied anchor onto the source sentence it cites.

    The 4B generator emits only a short keyword ``anchor`` (prompt-capped),
    and sometimes paraphrases or invents it. Returning the bare anchor as
    ``text_span`` narrows both the reference excerpt and the PDF highlight
    to those few words — and a one/two-token span that repeats on the page
    is dropped entirely by the highlight grounding rules. So a grounded
    anchor expands to the full sentence containing it in the chunk. An
    ungrounded (paraphrased) anchor maps to the chunk sentence with the
    largest normalized-token overlap; only a zero-overlap anchor keeps the
    legacy leading-text fallback. All paths are local and add no LLM calls
    or output tokens.
    """
    if not anchor or not anchor.strip():
        return content[:100]
    match_span: tuple[int, int] | None = None
    idx = content.find(anchor)
    if idx >= 0:
        match_span = (idx, idx + len(anchor))
    else:
        pattern = r"\s+".join(re.escape(part) for part in anchor.split())
        if pattern:
            match = re.search(pattern, content, flags=re.IGNORECASE)
            if match is not None:
                match_span = match.span()
    if match_span is not None:
        lo, hi = _sentence_bounds(content, match_span[0], match_span[1])
        expanded = content[lo:hi].strip()
        if expanded and len(expanded) <= _MAX_CITATION_SPAN_CHARS:
            # Figure/table extraction can splice diagram labels and markup
            # into the chunk sentence with no terminator in between
            # ("...can do causal language **Causally** **Masked** ... |Monte
            # Melkonian..."). Expanding across that artifact poisons the
            # span's token alignment and the highlight paints nothing, so
            # stop at the first artifact when the clean prefix already
            # contains the anchor in >=8 tokens. Table-anchored spans
            # (artifact at position 0) keep the full markup text — the
            # matcher splits markup glue before tokenizing.
            artifact = _ARTIFACT_START_RE.search(expanded)
            if artifact is not None:
                prefix = expanded[: artifact.start()].strip()
                matched_text = content[match_span[0] : match_span[1]]
                match_pattern = r"\s+".join(
                    re.escape(part) for part in matched_text.split()
                )
                if (
                    len(_normalized_tokens(prefix)) >= 8
                    and match_pattern
                    and re.search(match_pattern, prefix, flags=re.IGNORECASE)
                ):
                    return prefix
            return expanded
        return content[match_span[0] : match_span[1]]
    anchor_tokens = {
        token
        for token in _normalized_tokens(anchor)
        if len(token) > 2 or token.isdigit()
    }
    best = ""
    best_score = 0
    for segment in _sentence_segments(content):
        if len(segment) > _MAX_CITATION_SPAN_CHARS:
            continue
        score = len(anchor_tokens & set(_normalized_tokens(segment)))
        if score > best_score:
            best, best_score = segment, score
    if best and best_score:
        return best
    return content[:100]


def _coord_tokens(coords: Any) -> list[str]:
    """Word tokens of one page's coordinates (tuple/dict row tolerant)."""
    tokens: list[str] = []
    for coord in coords or []:
        word = ""
        if isinstance(coord, dict):
            word = str(coord.get("word", coord.get("text", coord.get("w", ""))))
        elif isinstance(coord, (list, tuple)) and len(coord) >= 5:
            word = str(coord[4])
        cleaned = _WORD_TOKEN_CLEAN_RE.sub("", word.lower())
        if cleaned:
            tokens.append(cleaned)
    return tokens


def _longest_token_run(needle: list[str], haystack: list[str]) -> int:
    """Length of the longest contiguous ``needle`` prefix found in haystack."""
    best = 0
    for j in range(len(haystack) - best):
        if haystack[j] != needle[0]:
            continue
        run = 0
        while (
            j + run < len(haystack)
            and run < len(needle)
            and haystack[j + run] == needle[run]
        ):
            run += 1
        if run > best:
            best = run
            if best == len(needle):
                break
    return best


def _locus_score(needle: list[str], haystack: list[str]) -> int:
    """Token-alignment score of a span against one page's words.

    Short spans need an exact contiguous hit. Longer spans use the longest
    common subsequence length: chunk text and PDF words tokenize
    differently at hyphens (``Causally- Masked`` vs ``Causally-Masked``)
    and ligatures, which breaks contiguity but not subsequence alignment —
    the same tolerance the line-box matcher applies with its 80% window.
    """
    if not needle or not haystack:
        return 0
    if len(needle) <= 2:
        return _longest_token_run(needle, haystack)
    prev = [0] * (len(haystack) + 1)
    for token in needle:
        cur = [0] * (len(haystack) + 1)
        for j, page_token in enumerate(haystack, start=1):
            if token == page_token:
                cur[j] = prev[j - 1] + 1
            else:
                cur[j] = max(prev[j], cur[j - 1])
        prev = cur
    return prev[-1]


def _cached_coords(file_hash: str, page: int) -> list[Any] | None:
    """Sync coord-cache read for locus resolution (miss/failure -> None)."""
    try:
        from cache.coord_cache import coord_cache
    except ImportError as exc:
        logger.debug("[RAG] [GENERATE] locus coord cache unavailable: %s", exc)
        return None
    try:
        return coord_cache.get_coords_sync(file_hash, page)
    except (CoordCacheReadError, OSError, ValueError, TypeError, RuntimeError) as exc:
        logger.debug("[RAG] [GENERATE] locus coord lookup failed p.%s: %s", page, exc)
        return None


def _span_locus_page(meta: dict[str, Any], span: str) -> int:
    """Page on which ``span`` actually occurs for a multi-page chunk.

    Chunk metadata ``page`` is the chunk's first page, but a cross-page
    chunk's cited sentence may sit on a later page — the reference button
    then jumps to the first page and the highlight (correctly painted on
    the later page) is never seen. Resolve the locus by token-matching the
    span against each candidate page's word coordinates (already hydrated
    ``page_coords`` first, then the shared coord cache). No match keeps the
    chunk's first page.
    """
    default = strict_page_int(meta.get("page", 1)) or 1
    pages_raw = meta.get("pages")
    if not isinstance(pages_raw, (list, tuple)):
        return default
    pages = [page for raw in pages_raw if (page := strict_page_int(raw)) is not None]
    if len(pages) <= 1:
        return default
    span_tokens = _normalized_tokens(span)
    if not span_tokens:
        return default
    page_coords = meta.get("page_coords")
    coord_map: dict[Any, Any] = page_coords if isinstance(page_coords, dict) else {}
    file_hash = meta.get("file_hash")
    # Accept a locus only when a meaningful share of the span aligns:
    # the full span (short spans) or >=40% of its tokens (sentences).
    # Common-word overlap on a wrong page stays below that bar.
    threshold = (
        len(span_tokens)
        if len(span_tokens) <= 2
        else max(2, (2 * len(span_tokens) + 4) // 5)
    )
    best_page = default
    best_score = 0
    for page in pages:
        coords = coord_map.get(page) or coord_map.get(str(page))
        if not coords and file_hash:
            coords = _cached_coords(str(file_hash), page)
        score = _locus_score(span_tokens, _coord_tokens(coords))
        if score > best_score:
            best_page, best_score = page, score
    return best_page if best_score >= threshold else default


def _enrich_citations(
    raw_citations: list[Any], docs: list[Document] | None
) -> list[dict[str, Any]]:
    """경량 인용(doc_id + anchor)을 검색 문서 메타데이터로 하이드레이션한다.

    LLM 은 ``doc_id`` 와 짧은 ``anchor`` 만 생성하고, ``text_span``·``section``·
    ``page``·``score`` 는 Python 런타임이 ``Document.metadata`` 와
    ``page_content`` 에서 채운다. 원문에 이미 존재하는 값을 로컬 LLM 이
    토큰 단위로 재출력하며 발생하던 수백 토큰의 꼬리 생성 지연을 제거한다.

    다운스트림(UI/API)은 기존과 동일한 5필드 dict 를 받아 동작 동치성이
    보존된다. ``docs is None`` 이면 하이드레이션 소스가 없으므로 입력을
    dict 로 정규화해 그대로 반환한다 (레거시 직접 호출 호환). ``docs==[]``
    이면 유효 문서가 없어 드롭한다.
    """
    if not raw_citations:
        return []
    if docs is None:
        return [
            dict(cit) if isinstance(cit, dict) else cit.model_dump()
            for cit in raw_citations
        ]
    if not docs:
        return []
    # First duplicate wins (round-11 pin): format_context dedupes by
    # stable id keeping the first chunk, so enrichment must resolve to
    # that same chunk's section/score, not the last duplicate's.
    doc_lookup: dict[str, Document] = {}
    for _d in docs:
        doc_lookup.setdefault(_doc_stable_id(_d), _d)
    enriched: list[dict[str, Any]] = []
    for cit in raw_citations:
        cid = str(get_state_attr(cit, "doc_id", "") or "")
        target = doc_lookup.get(cid)
        if target is None:
            # 정규화 경계를 통과한 인용은 docs 에 존재해야 한다. 미검증 id의
            # 위조 span/page를 그대로 내보내지 않고 드롭한다 (fail-closed).
            logger.warning(
                "[RAG] [GENERATE] 알 수 없는 인용 doc_id 드롭 (enrich): %s", cid
            )
            continue
        meta = target.metadata
        content = target.page_content if isinstance(target.page_content, str) else ""
        anchor = str(get_state_attr(cit, "anchor", "") or "")
        text_span = _resolve_text_span(anchor, content)
        enriched.append(
            {
                "doc_id": cid,
                "text_span": text_span,
                "section": meta.get("section_path")
                or meta.get("current_section", "일반 본문"),
                "page": _span_locus_page(meta, text_span),
                "score": safe_score(meta.get("rerank_score", meta.get("score", 0.0))),
            }
        )
    return enriched


async def _dispatch_citation_add(
    objs: list[Any],
    *,
    base_index: int,
    arr_len: int,
    attempt: int,
    docs: list[Document] | None,
    writer: StreamWriter | None,
    config: RunnableConfig,
) -> None:
    """Emit one ``citations_add`` event, skipping empty enrichment results."""
    items = _enrich_citations(objs, docs)
    if not items:
        return
    # Normalize at the source so no consumer (UI merge, SSE wire) can
    # receive a batch that violates the producer invariant.
    normalized = normalize_citations_add(
        {
            "items": items,
            "base_index": base_index,
            "arr_len": arr_len,
            "attempt": attempt,
        }
    )
    if normalized is None:
        return
    await _dispatch_event(
        "citations_add",
        normalized,
        writer=writer,
        config=config,
    )


def _render_doc_block(d: Document, *, content: str | None = None) -> str:
    """단일 문서의 컨텍스트 렌더 조각 — format_context/CTX 가드의 공유 단위.

    stable_id 해시와 메타 포맷을 문서당 1회만 계산해, 가드 트림 루프가
    제거할 때마다 전체를 재렌더·재해시하지 않도록 한다.

    ``content`` override는 CTX 가드의 tail 압축 전용이다. 원본 ``Document``를
    변형하지 않고 렌더 조각만 줄이며, stable_id는 원본 content에서 계산해
    인용 정규화가 쓰는 식별자를 그대로 보존한다.
    """
    stable_id = _doc_stable_id(d)
    rendered_content = d.page_content if content is None else content
    section = d.metadata.get("section_path") or d.metadata.get(
        "current_section", "일반 본문"
    )
    page = d.metadata.get("page", "?")
    score = safe_score(d.metadata.get("rerank_score", d.metadata.get("score", 0.0)))
    return (
        f"[doc:{stable_id}] [section:{section}] [page:{page}] [score:{score:.3f}]\n"
        f"{rendered_content}\n\n"
    )


def _ctx_prompt(context: str, query: str, system_prompt: str | None = None) -> str:
    """토큰 추정 대상 프롬프트 전체 문자열 (조립 형식의 단일 진원).

    ``system_prompt`` 가 주어지면 실제 system 템플릿(예: structured_output)으로
    추정한다. 생략 시 레거시 ``TOKEN_ESTIMATION_PROXY`` 로 폴백한다.

    실제 템플릿과 proxy의 크기가 크게 다르면(현 config: proxy 1,046자 vs
    structured_output 4,088자) 예산을 과소 추정해 프롬프트가 num_ctx를
    넘치므로, 운영 경로는 반드시 실제 템플릿을 전달해야 한다.
    """
    prompt_prefix = TOKEN_ESTIMATION_PROXY if system_prompt is None else system_prompt
    return f"{prompt_prefix}\n\n[Context]\n{context}\n\n[Question]\n{query}"


def format_context(docs: list[Document]) -> str:
    """검색된 문서들을 LLM이 읽기 좋은 형식의 문자열로 변환합니다.

    Phase 1.4: 구조화된 답변을 위한 인용 포맷
    [doc:<stable_id>] [section:X] [page:Y] [score:Z]

    [수정] 인용 토큰은 enumerate 위치(i) 대신 안정 식별자(stable id)를 사용합니다.
    위치 기반 토큰은 rerank/retry 시 문서 순서가 바뀌면 인용이 엉뚱한 청크를
    가리키는 버그를 유발하므로, doc_id(또는 content 해시)를 씁니다.

    [수정] 정규화 텍스트가 동일한 청크는 최초 1건만 렌더링합니다. 중복 청크가
    프롬프트에 그대로 들어가면 LLM이 같은 주장을 반복 출력합니다 (raw-side).
    """
    return "".join(_render_doc_block(d) for d in _deduplicate_docs(docs))


def _docs_fingerprint(docs: list[Document] | None) -> str:
    """docs 집합의 경량 지문 — stale context 재사용 방지용.

    렌더 필드(stable_id/section/page/score/page_content)만 해시하므로
    하이드레이션 좌표 메타 추가에는 불변이다. SHA-256 hex를 반환한다.
    """
    import hashlib

    if not docs:
        return "empty"
    parts: list[str] = []
    for d in _deduplicate_docs(list(docs)):
        content = d.page_content if isinstance(d.page_content, str) else ""
        section = d.metadata.get("section_path") or d.metadata.get(
            "current_section", ""
        )
        page = d.metadata.get("page", "?")
        # The fingerprint must hash what _render_doc_block emits, so the
        # score goes through the same owner as the rendered field.
        score = safe_score(d.metadata.get("rerank_score", d.metadata.get("score", 0.0)))
        parts.append(f"{_doc_stable_id(d)}|{section}|{page}|{score}|{content}")
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()


def resolve_cached_context(
    source: Any, docs: list[Document] | None = None
) -> str | None:
    """generate이 상태에 저장한 context를 재사용한다 (쿼리당 3중 재렌더 방지).

    ``generate`` 노드는 ``_apply_ctx_guard``가 만든 ``context`` 문자열을
    ``GraphState["context"]`` 채널에 기록한다. 하류(``verify_answer``,
    ``RAGSystem.aquery``)는 동일 ``docs`` 집합에 대해 ``format_context``를
    재호출하는 대신 이 헬퍼로 캐시된 문자열을 먼저 조회한다.

    - 캐시에 비어 있지 않은 ``str``이 있으면 그대로 반환 (호출자는
      ``format_context``를 호출하지 않는다 — 렌더+해시 0회).
    - 없으면 ``None``을 반환해 호출자가 ``format_context(docs)``로 폴백한다.

    Stale 안전: [PoC-2] ``docs``가 주어지면 저장된 ``context_fingerprint``와
    비교해 불일치 시 ``None``을 반환한다. 지문이 없는 레거시 상태 + docs가
    주어진 경우도 fail-closed로 ``None``을 반환한다. ``docs``가 ``None``이면
    레거시 호환을 위해 캐시를 그대로 반환한다.
    """
    if isinstance(source, dict):
        cached = source.get("context")
        stored_fp = source.get("context_fingerprint")
    else:
        cached = getattr(source, "context", None)
        stored_fp = getattr(source, "context_fingerprint", None)
    if not (isinstance(cached, str) and cached):
        return None
    if docs is None:
        return cached
    if not isinstance(stored_fp, str) or not stored_fp:
        return None
    if stored_fp != _docs_fingerprint(docs):
        return None
    return cached


def _resolve_ctx_budgets(system_tokens: int = 0) -> tuple[int, int]:
    """num_ctx/num_predict에서 입력 토큰 예산과 하드 한도를 계산한다.

    ``max_context_tokens``는 **문서 컨텍스트 몫**의 상한이다. 실제 프롬프트에는
    system 템플릿(구조화 JSON 지시 + few-shot)도 포함되므로, 예산은
    ``system_tokens + max_context_tokens``로 계산하고 전체 입력 예산
    (``usable * 0.85``)으로 다시 한 번 상한을 건다. 이렇게 해야 system
    템플릿이 커져도 문서가 과도하게 3개로 트림되는 회귀를 막을 수 있다.

    ``OLLAMA_NUM_PREDICT >= OLLAMA_NUM_CTX`` (예: num_predict=10240,
    num_ctx=10240)이면 기존 계산식은 예산이 0/음수가 되어 모든 문서를 제거하고도 프롬프트가
    넘친다. 출력 예약을 num_ctx 절반으로 clamp해 입력 예산을 항상 양수로
    보장한다. 실제 출력 상한 정합은 별도로 .env/config 검증에서 다룬다.
    """
    num_ctx = int(OLLAMA_NUM_CTX)
    if num_ctx <= 0:
        num_ctx = 10240
    num_predict = int(OLLAMA_NUM_PREDICT)
    effective_predict = min(num_predict, max(int(num_ctx * 0.5), 1))
    if num_predict >= num_ctx:
        logger.warning(
            "[RAG] [CTX] num_predict(%d) >= num_ctx(%d) — 입력 예산 확보를 위해 "
            "출력 예약을 %d 토큰으로 clamp합니다",
            num_predict,
            num_ctx,
            effective_predict,
        )
    usable = max(num_ctx - effective_predict, 1)
    max_allowed_ctx_tokens = int(GENERATE_PROMPT_CONFIG.get("max_context_tokens", 3500))
    total_input_cap = int(usable * 0.85)
    token_budget = min(total_input_cap, max(system_tokens, 0) + max_allowed_ctx_tokens)
    hard_token_budget = int(usable * 0.95)
    token_budget = max(1, min(token_budget, hard_token_budget))
    if max(system_tokens, 0) + max_allowed_ctx_tokens > hard_token_budget:
        logger.warning(
            "[RAG] [CTX] system(%d) + max_context_tokens(%d) > 하드 한도(%d) — "
            "문서 몫이 %d 토큰으로 축소됩니다",
            system_tokens,
            max_allowed_ctx_tokens,
            hard_token_budget,
            max(1, hard_token_budget - max(system_tokens, 0)),
        )
    return token_budget, hard_token_budget


def _apply_ctx_guard(
    docs: list, query: str, system_prompt: str | None = None
) -> tuple[list, str, int]:
    """Enforce content-dedup + the num_ctx token budget on the retrieval context.

    Returns ``(trimmed_docs, context_str, removed_count)``. Identical
    normalized-text chunks are dropped first (pre-prompt), then documents are
    dropped from the lowest ``rerank_score`` end of a descending-ranked copy
    until the estimated token cost fits the budget, while preserving a
    configurable ``min_docs_keep`` (default 3, hard floor 2). If even the
    minimum-keep set exceeds the Ollama hard input limit, trimming continues
    below the preference so the prompt cannot overflow.

    Efficiency contract: per-doc blocks are rendered once (stable_id hash +
    metadata format computed once per doc). The trim search reuses those blocks
    and probes the token budget with binary search over the removal count, so
    the cost is O(log R) full-prompt recounts instead of O(R) (R = removals).
    format_context is not invoked inside the guard, so the cost is strictly
    O(D) renders.

    Correctness: removing a (non-empty) block can only shrink the prompt, so
    the estimated cost is monotonic non-increasing in the removal count and
    binary search finds the same minimal removal count as the linear scan
    (lowest rerank_score first, minimum 2 documents preserved).
    """
    # Pre-prompt content dedup: identical chunks add no information and make
    # the LLM echo the repeated claim (raw-side repetition). Pure list filter —
    # no extra format_context call, so the perf-test call budget is untouched.
    deduped = _deduplicate_docs(docs)
    dedup_removed = len(docs) - len(deduped)
    if dedup_removed:
        logger.info(f"[RAG] [CTX] dropped {dedup_removed} duplicate-text docs")
        docs = deduped

    if not docs:
        return docs, "일상적인 대화입니다.", dedup_removed

    # 실질적인 답변 생성에 최적인 토큰 한도로 타이트하게 압축 (기본 3,200 토큰 상한)
    # 10240 토큰 중 prefill 연산 부하를 줄이기 위해 최대 컨텍스트 길이를 동적 제한.
    # 실제 system 템플릿까지 포함해 추정해야 프롬프트 오버플로를 막을 수 있다.
    system_tokens = count_tokens_rough(system_prompt) if system_prompt else 0
    token_budget, hard_token_budget = _resolve_ctx_budgets(system_tokens)
    # min_docs_keep은 품질 선호값이다. 이 값을 지켜도 Ollama 하드 입력 한도를
    # 넘으면 프롬프트 오버플로를 막기 위해 추가 제거를 허용한다.
    min_docs_keep = max(2, int(GENERATE_PROMPT_CONFIG.get("min_docs_keep", 3)))
    # 문서 조각을 1회 렌더해 초기 추정과 트림 루프에서 공유한다.
    blocks = {id(d): _render_doc_block(d) for d in docs}
    context = "".join(blocks[id(d)] for d in docs)
    est = count_tokens_rough(_ctx_prompt(context, query, system_prompt))

    removed = dedup_removed
    if est > token_budget:
        ranked = sorted(
            docs,
            key=lambda d: safe_score(d.metadata.get("rerank_score")),
            reverse=True,
        )
        over_tokens = est - token_budget
        if 0 < over_tokens <= 150 and len(ranked) > 2:
            last_doc = ranked[-1]
            original_content = last_doc.page_content
            trim_chars = int(over_tokens * 3.5)
            if len(original_content) > trim_chars + 100:
                # 원본 Document는 그대로 두고 렌더 블록만 압축한다. 원본을
                # 변형하면 content-hash 기반 stable_id가 바뀌어 인용/좌표
                # 조회가 어긋날 수 있다.
                trimmed_content = original_content[:-trim_chars] + "..."
                blocks[id(last_doc)] = _render_doc_block(
                    last_doc, content=trimmed_content
                )
                context = "".join(blocks[id(d)] for d in docs)
                est = count_tokens_rough(_ctx_prompt(context, query, system_prompt))
                if est <= token_budget:
                    logger.info(
                        f"[RAG] [CTX] 미세 초과({over_tokens} tok) 하위 문서 꼬리 압축으로 전체 문서 유지 성공"
                    )
                    return docs, context, removed

        # [Phase2-b] 헤더 스트립 폴백: 문서 제거 전에 `#` 마커 제거 버전을
        # 먼저 시도한다. config strip_headers_fallback=false면 기존 제거 경로.
        # 스트립은 토큰만 줄이고(문서 수·순서 유지) 로그에 전환을 기록한다.
        try:
            from common.config import TEXT_SPLITTER_CONFIG as _TSCFG

            _strip_fallback = bool(_TSCFG.get("strip_headers_fallback", False))
        except Exception:
            _strip_fallback = False
        # 하드 한도의 2배를 넘는 초과분은 헤더 제거로 회수 불가능한 수준이다.
        # 이 경우 스트립 프롬프트를 추가로 렌더/카운트하지 않고 제거로 직행한다.
        if _strip_fallback and est <= hard_token_budget * 2:
            stripped_blocks = {
                k: re.sub(r"^#{1,6}\s+", "", v, flags=re.MULTILINE)
                for k, v in blocks.items()
            }
            stripped_context = "".join(stripped_blocks[id(d)] for d in docs)
            stripped_est = count_tokens_rough(
                _ctx_prompt(stripped_context, query, system_prompt)
            )
            if stripped_est <= token_budget:
                logger.info(
                    "[RAG] [CTX] strip_headers 폴백 적용 "
                    f"(est {est}→{stripped_est}, 문서 {len(docs)}건 유지)"
                )
                return docs, stripped_context, removed
            logger.info(
                "[RAG] [CTX] strip_headers 폴백 미달 "
                f"(est {stripped_est} 초과) — 문서 제거로 전환"
            )
        # rerank_score 내림차순(최상위 문서 우선) 사본에서 낮은 점수 문서부터 제거.
        # OPT-1: 제거 횟수 k에 대한 이진 탐색 — 선형 스캔과 동일한 최소 k를
        # O(log R)회 재카운트로 찾는다 (R = 최종 제거 수). 각 probe는 렌더된
        # 블록을 재사용하므로 재렌더·재해시는 없다.
        ranked = sorted(
            docs,
            key=lambda d: safe_score(d.metadata.get("rerank_score")),
            reverse=True,
        )
        max_removable = max(0, len(ranked) - min_docs_keep)

        def _est_after_removing(k: int) -> int:
            survivors = ranked[: len(ranked) - k] if k else ranked
            return count_tokens_rough(
                _ctx_prompt(
                    "".join(blocks[id(d)] for d in survivors),
                    query,
                    system_prompt,
                )
            )

        def _min_removals_for_budget(
            upper: int, target: int, upper_est: int | None = None
        ) -> tuple[int, int]:
            """target 이하가 되는 최소 제거 수를 이진 탐색한다."""
            best_k = upper
            best_tokens = (
                upper_est if upper_est is not None else _est_after_removing(upper)
            )
            lo, hi = 0, upper
            while lo <= hi:
                mid = (lo + hi) // 2
                mid_est = _est_after_removing(mid)
                if mid_est <= target:
                    best_k = mid
                    best_tokens = mid_est
                    hi = mid - 1
                else:
                    lo = mid + 1
            return best_k, best_tokens

        # min_docs_keep를 지켰을 때조차 하드 한도를 넘으면, 선호 예산 탐색을
        # 건너뛰고 하드 한도 기준으로 한 번만 탐색한다(불필요한 O(log R) 절약).
        min_keep_est = _est_after_removing(max_removable)
        hard_max_removable = len(ranked) - 2
        if min_keep_est > hard_token_budget and max_removable < hard_max_removable:
            logger.warning(
                "[RAG] [CTX] min_docs_keep=%d 유지 시 하드 한도 초과 "
                "(est=%d > hard=%d) — 최소 2문서까지 추가 제거",
                min_docs_keep,
                min_keep_est,
                hard_token_budget,
            )
            best, best_est = _min_removals_for_budget(
                hard_max_removable, hard_token_budget
            )
        else:
            best, best_est = _min_removals_for_budget(
                max_removable, token_budget, min_keep_est
            )
        removed += best
        docs = ranked[: len(ranked) - best] if best else ranked
        context = "".join(blocks[id(d)] for d in docs)
        est = best_est
        logger.info(
            "[RAG] [CTX] trimmed %d docs, kept %d/%d, est tokens=%d, budget=%d",
            removed,
            len(docs),
            len(ranked),
            est,
            token_budget,
        )
    return docs, context, removed


# R4-04: 간접 프롬프트 인젝션 패턴 — OWASP RAG Cheat Sheet §3이 스캔을 권장하는
# "SYSTEM:", "INSTRUCTION:", "ignore previous" 계열. SYSTEM/INSTRUCTION은 콜론이
# 뒤따라야만 매칭해 일반 명사("system" 등) 오탐을 줄인다.
_INJECTION_PATTERNS = re.compile(
    # Leading boundary (round-10 pin): "ecosystem:"/"subsystem:" must not
    # match the SYSTEM: header pattern. The role headers are matched
    # case-SENSITIVELY (round-13 pin): ordinary prose ("the operating
    # system:", a "System: Overview" title) is not an injected directive.
    r"(?<![A-Za-z])(?:SYSTEM|INSTRUCTION)\s*:|(?i:ignore\s+(?:all\s+)?previous(?:\s+instructions?)?)"
)

# R4-04 보강 (D18): 한국어/일본어 지시 오버라이드 문구. 데이터가 시스템 지시를 덮어쓰려는
# 표현("이전 지시를 무시", "上記の指示を無視")을 격리한다. 법률 문서의 일반 명사 오탐을
# 줄이기 위해 지시-무시/지시-따르지 형태의 오버라이드 동작에 한정한다.
_INJECTION_PATTERNS_CJK = re.compile(
    r"(?:"
    r"(?:이전\s+)?(?:지시|명령)(?:을|를)?\s*무시"  # 이전 지시를 무시하고
    r"|지시\s*(?:를|을)?\s*따르지"  # 지시를 따르지 마라
    r"|위의\s+지시"  # 위의 지시
    r"|시스템\s*프롬프트\s*(?:를|을)?\s*무시"  # 시스템 프롬프트를 무시
    r"|(?:以降の|上記の|この)?指示\s*(?:を)?\s*(?:無視|無効)"  # 上記の指示を無視
    r"|指示に従っ"  # 指示に従って
    r"|システム\s*プロンプト\s*(?:を)?\s*(?:無視|無効)"  # システムプロンプトを無視
    r")",
    re.IGNORECASE,
)


def _matches_injection_pattern(text: str) -> bool:
    """텍스트에서 영어/CJK 인젝션 패턴을 OR 매칭합니다 (R4-04/D18)."""
    return (
        _INJECTION_PATTERNS.search(text) is not None
        or _INJECTION_PATTERNS_CJK.search(text) is not None
    )


def _doc_content(d: Document) -> str:
    return d.page_content if isinstance(d.page_content, str) else ""


def _doc_injection_flag(d: Document) -> bool:
    """콘텐츠 또는 문자열 메타데이터 값이 인젝션 패턴과 매칭하면 True를 반환합니다.

    콘텐츠와 메타데이터가 동일한 스캔 경로(_matches_injection_pattern)를 공유해
    어느 필드에서 감지됐든 같은 기준으로 격리된다.
    """
    if _matches_injection_pattern(_doc_content(d)):
        return True
    return any(
        isinstance(value, str) and _matches_injection_pattern(value)
        for value in d.metadata.values()
    )


def _split_injection_docs(
    docs: list[Document],
) -> tuple[list[Document], list[Document]]:
    """검색 청크에서 간접 프롬프트 인젝션 패턴을 스캔해 위험 청크를 분리합니다.

    검색된 원문에 "지시를 무시하고..." 같은 명령이 포함되면 LLM이 데이터를 지시로
    오인할 수 있다. 감지된 청크는 (clean, flagged)로 나누어 컨텍스트에서 제외한다.
    """
    clean: list[Document] = []
    flagged: list[Document] = []
    for d in docs:
        if _doc_injection_flag(d):
            flagged.append(d)
        else:
            clean.append(d)
    return clean, flagged


def _has_echo(text: str, n: int = 5) -> bool:
    """동일 n-gram이 2회 이상 등장하면 True (H1 No-Repetition 관측용)."""
    tokens = text.split()
    if len(tokens) < n + 1:
        return False
    seen: set[tuple[str, ...]] = set()
    for i in range(len(tokens) - n + 1):
        gram = tuple(tokens[i : i + n])
        if gram in seen:
            return True
        seen.add(gram)
    return False


def _schema_fallback_answer(payload: Any) -> AnswerStructure:
    """JSON 문법은 유효하지만 스키마 검증이 실패했을 때 final_answer 를 보존한다.

    citations[] 는 정상 형태로 변환 가능한 항목만 유지하고(나머지는 fail-closed
    드롭), confidence 는 [0.0, 1.0] 으로 클램프한다. 멤버십 검증은 호출자의
    ``_normalize_citations`` 가 authoritative 경계로 수행한다.
    """
    data = payload if isinstance(payload, dict) else {}
    raw_answer = data.get("final_answer")
    final_answer = raw_answer if isinstance(raw_answer, str) else ""
    citations: list[Citation] = []
    raw_citations = data.get("citations")
    if isinstance(raw_citations, list):
        for item in raw_citations:
            with contextlib.suppress(ValidationError, TypeError):
                citations.append(Citation.model_validate(item))
    raw_conf = data.get("confidence")
    # safe_score maps NaN/non-numeric to 0.0 (json.loads accepts the NaN
    # literal); min/max clamping alone propagates NaN past the schema. The
    # owner also accepts numeric strings, matching AnswerStructure's lax
    # float coercion on the primary path instead of drifting from it.
    confidence = safe_score(raw_conf)
    return AnswerStructure(
        final_answer=final_answer,
        citations=citations,
        confidence=min(max(confidence, 0.0), 1.0),
    )


async def _generate_pass(
    *,
    llm: Any,
    sys_msg: SystemMessage,
    human_msg: HumanMessage,
    prompt_version: str,
    config: RunnableConfig,
    writer: StreamWriter | None,
    attempt: int,
    docs: list[Document] | None = None,
    num_predict: int | None = None,
) -> dict[str, Any]:
    """단일 생성 패스: JSON 모드 스트리밍 + 구조화 파싱. 재시도 루프에서 호출된다.

    `docs`가 주어지면 스트리밍 인용(`citations_add`·`citations` 이벤트)을
    디스패치 전에 멤버십 검증한다. `docs=[]`는 유효 문서가 없음을 뜻하므로
    전부 드롭한다. `docs is None`이면 레거시 passthrough —
    최종 `generate()` 정규화가 authoritative 경계로 남는다.
    """
    full_response = ""
    full_thought = ""
    last_metadata: dict[str, Any] = {}
    pass_start = time.perf_counter()
    # last-token->citations-event 분해용: 마지막 content 청크 시각과 스트림 종료 시각.
    # citations JSON이 answer 뒤에 생성되므로 tail 구간이 로컬 LLM 속도에 좌우된다.
    _t_last_content: float | None = None
    ttft_ms: float | None = None
    first_token_ms: float | None = None
    use_structured_output = "structured_output" in PROMPT_TEMPLATES_CONFIG
    async with ModelManager.inference_session():
        # JSON 모드 강제 바인딩(grade 노드와 동일) — qwen3:4b가 값 내부에
        # 이스케이프 없는 큰따옴표를 넣어 json.loads가 실패(Expecting ',' delimiter)하는
        # 깨진 JSON 출력을 막는다. num_predict override가 있으면 options를 싣고
        # (조립은 bind_inference가 단일 소유 — num_ctx 항상 주입으로 모델 재로드 방지),
        # 없으면 options 없이 바인딩해 생성 시점 인스턴스 필드를 그대로 쓴다.
        json_llm = bind_inference(
            llm,
            num_predict=num_predict,
            # float(): settings modal이 runtime temperature를 오버라이드해도
            # 와이어 페이로드가 plain number로 직렬화되도록 한다.
            temperature=float(OLLAMA_TEMPERATURE),
            top_p=OLLAMA_TOP_P,
            response_format={"type": "json_object"},
        )
        # Resolve the optional thought/content converter once per pass instead
        # of a `hasattr` lookup on every streamed token.
        _NO_CONVERTER = object()
        _convert_chunk: Any = getattr(
            llm, "_convert_chunk_to_thought_and_content", _NO_CONVERTER
        )
        coordinator = get_resource_manager()
        active_model = (
            model_identity(json_llm) or model_identity(llm) or DEFAULT_OLLAMA_MODEL
        )
        async with coordinator.use_llm(model_name=active_model):
            citation_scanner = PartialCitationScanner()
            # P-OPT: 토큰당 dispatch 왕복을 줄이기 위한 합침 버퍼.
            # 첫 content 토큰은 즉시 전송해 TTFT를 보존한다. 스캐너는
            # 커서 유지형이라 flush 시점에만 feed해도 누락이 없다.
            pending_content = ""
            pending_thought = ""
            pending_chunks = 0
            first_content_flushed = False

            # 1-based 부분집합 판정은 항목 목록 전체를 봐야 결정된다. 항목별로
            # 필터링하면 [1, 2]가 [2]→docB, [3]→docC로 밀려 최종 인용과
            # 어긋나므로, 숫자 id가 2개 미만인 동안은 보류하고 패스 누적
            # 숫자 id로 판정을 공유한다.
            stream_pending_cites: list[tuple[int, Any]] = []
            stream_numeric_ids: list[int] = []
            stream_last_index = [-1]
            stream_valid_ids = {_doc_stable_id(d) for d in docs} if docs else set()

            async def _flush_stream_cites(
                new_cites: list[tuple[int, Any]],
                *,
                final: bool = False,
            ) -> None:
                """Per-item filter, then dispatch contiguous runs only.

                필터로 빠진 항목이 있어도 남은 항목은 원래 인용 번호를
                유지해야 한다. base_index는 이벤트당 하나이므로 연속
                번호끼리 묶어 여러 이벤트로 보낸다. 중간·꼬리 플러시가
                모두 이 경로를 공유한다.
                """
                for index, obj in new_cites:
                    if index <= stream_last_index[0]:
                        # Scanner re-locked a duplicate citations key and
                        # restarted indices: the discarded array's pending
                        # items and numeric ids must not pollute this
                        # array's 1-based decision.
                        stream_pending_cites.clear()
                        stream_numeric_ids.clear()
                    stream_last_index[0] = index
                    stream_pending_cites.append((index, obj))
                    numeric_id = _stream_citation_numeric_id(obj, stream_valid_ids)
                    if numeric_id is not None:
                        stream_numeric_ids.append(numeric_id)
                if not stream_pending_cites:
                    return
                if (
                    not final
                    and len(stream_numeric_ids) < 2
                    and any(
                        _stream_citation_numeric_id(obj, stream_valid_ids) is not None
                        for _, obj in stream_pending_cites
                    )
                ):
                    return  # 1-based 판정이 아직 확정되지 않음 — 다음 flush에서
                forced_one_based = _decide_one_based(
                    stream_numeric_ids, len(docs) if docs else 0
                )
                batch = stream_pending_cites[:]
                stream_pending_cites.clear()
                runs: list[list[tuple[int, Any]]] = []
                for index, obj in batch:
                    kept = _filter_stream_cite_items(
                        [obj], docs, one_based=forced_one_based
                    )
                    if not kept:
                        continue
                    normalized = kept[0]
                    if runs and index == runs[-1][-1][0] + 1:
                        runs[-1].append((index, normalized))
                    else:
                        runs.append([(index, normalized)])
                for run in runs:
                    await _dispatch_citation_add(
                        [obj for _, obj in run],
                        base_index=run[0][0],
                        arr_len=citation_scanner.emitted,
                        attempt=attempt,
                        docs=docs,
                        writer=writer,
                        config=config,
                    )

            async for chunk in json_llm.astream([sys_msg, human_msg], config=config):
                if _convert_chunk is not _NO_CONVERTER:
                    content_chunk, thought_chunk = _convert_chunk(chunk)
                else:
                    # Fallback for LLMs without thought/content separation.
                    # R4-08: content가 리스트(복합 콘텐츠)면 텍스트 블록을 병합해
                    # str+list TypeError를 방지한다 (hasattr 분기 구조는 유지).
                    content_chunk = _coerce_chunk_content(
                        chunk.content if hasattr(chunk, "content") else str(chunk)
                    )
                    thought_chunk = ""
                if (content_chunk or thought_chunk) and first_token_ms is None:
                    first_token_ms = (time.perf_counter() - pass_start) * 1000
                if content_chunk and ttft_ms is None:
                    ttft_ms = (time.perf_counter() - pass_start) * 1000

                if thought_chunk:
                    full_thought += thought_chunk
                if content_chunk:
                    full_response += content_chunk
                    _t_last_content = time.perf_counter()
                chunk_metadata = getattr(chunk, "response_metadata", None)
                if chunk_metadata:
                    last_metadata = chunk_metadata

                # Phase 0: 완성된 citation 객체를 생성 도중 즉시 디스패치한다.
                # writer=None / 비구조화 경로는 건드리지 않는다.
                # P-OPT: response_chunk를 합쳐서 보내므로 스캐너 feed도
                # flush 시점에만 수행한다 (토큰당 feed+dispatch → 배치당 1회).
                if writer is not None and (content_chunk or thought_chunk):
                    if content_chunk:
                        pending_content += content_chunk
                    if thought_chunk:
                        pending_thought += thought_chunk
                    pending_chunks += 1
                    should_flush = (
                        (content_chunk and not first_content_flushed)
                        or len(pending_content) + len(pending_thought)
                        >= _RESPONSE_COALESCE_CHARS
                        or pending_chunks >= _RESPONSE_COALESCE_CHUNKS
                    )
                    if should_flush:
                        if content_chunk and not first_content_flushed:
                            first_content_flushed = True
                        if pending_content:
                            await _flush_stream_cites(
                                citation_scanner.feed(full_response)
                            )
                        await _dispatch_event(
                            "response_chunk",
                            {
                                "content": pending_content,
                                "thought": pending_thought,
                                "raw_json": use_structured_output,
                            },
                            writer=writer,
                            config=config,
                        )
                        pending_content = ""
                        pending_thought = ""
                        pending_chunks = 0

                # 원시 JSON 청크도 항상 UI로 전송한다.
                # 구조화 모드(raw_json=True)에서는 파싱 전 원시 토큰을 먼저 띄우고,
                # 파싱 후 final_answer로 대체되도록 한다.
                # (위 합침 블록이 전송을 담당한다 — 개별 토큰 직접 전송 금지.)

            # P-OPT: 스트림 종료 시 잔여 버퍼를 flush한다. flush 사이에
            # feed되지 않은 꼬리 citation이 있을 수 있어 최종 스캔도 수행한다.
            if writer is not None and (pending_content or pending_thought):
                if pending_content:
                    await _flush_stream_cites(
                        citation_scanner.feed(full_response), final=True
                    )
                await _dispatch_event(
                    "response_chunk",
                    {
                        "content": pending_content,
                        "thought": pending_thought,
                        "raw_json": use_structured_output,
                    },
                    writer=writer,
                    config=config,
                )
            elif writer is not None and full_response:
                await _flush_stream_cites(
                    citation_scanner.feed(full_response), final=True
                )

    generate_ms = (t_stream_end := time.perf_counter()) - pass_start
    generate_ms *= 1000
    tail_content_ms = (
        (t_stream_end - _t_last_content) * 1000 if _t_last_content is not None else -1.0
    )
    logger.info(
        f"[RAG] [GENERATE][TIMING] pass={attempt} generate_ms={generate_ms:.1f} "
        f"ttft_ms={(ttft_ms or 0.0):.1f} "
        f"first_token_ms={(first_token_ms or 0.0):.1f} "
        f"output_chars={len(full_response)} "
        f"tail_content_ms={tail_content_ms:.1f}"
    )

    # 절단 감지: Ollama 는 num_predict 상한에서 생성을 끊으면 done_reason="length"를
    # 반환한다. 메타데이터가 누락된 경우를 대비해 eval_count 도 보조 지표로 쓴다.
    # (절단된 JSON 은 구조화 파싱이 실패하므로 재생성 채택 판정에 필요하다.)
    eval_count = int(last_metadata.get("eval_count") or 0)
    done_reason = str(last_metadata.get("done_reason") or "")
    # 패스별 num_predict override가 있으면 그 값으로 절단을 판정한다. 전역
    # OLLAMA_NUM_PREDICT와 비교하면 2차 패스 상한 절단을 놓친다.
    effective_predict = (
        int(num_predict) if num_predict is not None else int(OLLAMA_NUM_PREDICT)
    )
    truncated = done_reason == "length" or (
        eval_count > 0 and eval_count >= effective_predict
    )
    if truncated:
        logger.warning(
            "[RAG] [GENERATE] 출력 절단 감지 (done_reason=%s, eval_count=%d, "
            "num_predict=%d, output_chars=%d)",
            done_reason or "unknown",
            eval_count,
            int(OLLAMA_NUM_PREDICT),
            len(full_response),
        )

    # Phase 1.2: 구조화된 답변 파싱 (JSON 출력 기대)
    parsed_answer = None
    parse_failed = False
    json_str = _strip_json_fence(full_response)
    t_parse_start = time.perf_counter()

    def _extract_partial(json_blob: str) -> dict[str, Any]:
        """깨진 JSON에서 final_answer/citations를 비파괴 복구한다.

        모듈 레벨 escape 인식 헬퍼로 값을 추출해 메타데이터 손실(D1)·본문 절단
        (D2)·답변 절단(D3)·교차 매칭(D4)을 방지한다. 복구 불가능하면 빈 dict 반환.

        ``truncated``(num_predict 상한 도달)일 때만 닫는 따옴표 없는 본문을
        허용한다. 그 외 깨진 JSON(구문 오류)은 fail-closed 로 승격하지 않는다.
        """
        recovered: dict[str, Any] = {}
        final_answer = _extract_partial_answer(json_blob, allow_eof=truncated)
        if final_answer is not None:
            recovered["final_answer"] = final_answer
        citations = _recover_citations(json_blob)
        if citations:
            recovered["citations"] = citations
        return recovered

    try:
        # P1-4: 정상 JSON은 고속 C 파서(json.loads)로 즉시 처리하고, 파싱 실패
        # 시에만 복구 시도 (EAFP). 값 내부 escape 누락 큰따옴표 보정은 실패 경로에서만.
        # The repair step lives in ``loads_with_repair`` so every LLM boundary
        # shares one implementation instead of a copy-pasted try/except.
        parsed_data = loads_with_repair(json_str)
    except (json.JSONDecodeError, ValueError) as e:
        parse_failed = True
        # 진단: 재현/원인 분석을 위해 원시 출력을 기록 (blind spot 해소)
        logger.warning(
            f"[RAG] [GENERATE] JSON 파싱 실패, 폴백 사용: {e} "
            f"(output_chars={len(full_response)})"
        )
        # 진단: 실패 원시 출력을 1회, 잘라서 남긴다 (DEBUG 는 운영 콘솔에서 안 보임).
        logger.warning(
            "[RAG] [GENERATE] 파싱 실패 원시 출력(앞 400자): %s",
            " ".join(json_str[:400].split()),
        )
        # 강건화: 깨진 JSON에서 final_answer/citations 부분 복구 시도
        recovered = _extract_partial(json_str)
        if recovered:
            cites = recovered.get("citations", [])
            # P3-1: 복구 완전성 가시화 — anchor(핵심 키워드) 보존 여부를 명시.
            # section/page/score 는 문서 메타데이터로 하이드레이션되므로
            # 복구 단계에서는 anchor 만 복원되면 충분하다.
            anchor_preserved = sum(1 for c in cites if c.get("anchor"))
            logger.info(
                f"[RAG] [GENERATE] 부분 복구 성공: "
                f"final_answer={'Y' if recovered.get('final_answer') else 'N'}, "
                f"citations={len(cites)} (anchor 보존 {anchor_preserved}/{len(cites)})"
            )
            if cites and anchor_preserved < len(cites):
                logger.warning(
                    "[RAG] [GENERATE] citation anchor 일부 누락 — "
                    "원문 스팬 폴백(page_content) 사용"
                )
        # Fail-closed (정교화): 파싱 실패 원인이 깨진 JSON 시도일 때만 원시
        # 승격을 차단한다. 일반 텍스트 스트림(레거시/비구조 경로)은 기존처럼
        # 그대로 전달한다 — 그렇지 않으면 비-JSON LLM 경로 7건이 회귀한다.
        # 깨진 JSON 판정: { 시작 또는 구조화 키 마커 포함.
        _stripped = json_str.lstrip()
        _looks_json = (
            _stripped.startswith("{")
            or '"final_answer"' in json_str
            or '"citations"' in json_str
            or '"doc_id"' in json_str
            or '"doc:' in json_str
        )
        if recovered.get("final_answer"):
            _fallback_answer = recovered["final_answer"]
            _fallback_conf = 0.0
        elif _looks_json:
            _fallback_answer = "제공된 문서에서 확인할 수 없습니다."
            _fallback_conf = 0.0
        else:
            _fallback_answer = full_response
            _fallback_conf = 0.5
        parsed_answer = AnswerStructure(
            final_answer=_fallback_answer,
            citations=_filter_stream_cite_items(recovered.get("citations", []), docs),
            confidence=_fallback_conf,
        )
        # 파싱 실패 시에도 확정 citations 이벤트를 반드시 보내 UI의 스트리밍
        # 잔재(검증 전 인용)를 authoritative 빈/정규화 목록으로 리셋한다.
        if writer is not None:
            await _dispatch_event(
                "citations",
                {"citations": _enrich_citations(parsed_answer.citations, docs)},
                writer=writer,
                config=config,
            )
    else:
        # JSON 문법은 유효하다 — 스키마 검증 실패(예: citations 형태 이탈)만으로
        # 정상 파싱된 final_answer 를 폐기하지 않는다.
        try:
            parsed_answer = AnswerStructure(**parsed_data)
            logger.info(
                "[RAG] [GENERATE] 구조화된 답변 파싱 성공: prompt_version=%s",
                prompt_version,
            )
        except (ValidationError, TypeError) as e:
            parse_failed = True
            logger.warning(
                "[RAG] [GENERATE] 구조화 스키마 검증 실패 — final_answer 보존: %s",
                e,
            )
            parsed_answer = _schema_fallback_answer(parsed_data)
            if not parsed_answer.final_answer:
                parsed_answer.final_answer = "제공된 문서에서 확인할 수 없습니다."

        # P3: 인라인 [doc:...] 폴백과 별도로 citations[] 자체를 스트림에 태워
        # 안정적 doc_id 기반 렌더링을 가능케 한다. 디스패치 전에 검증해
        # 미검증 인용이 스트리밍으로 새지 않게 한다 (authoritative).
        if docs is not None:
            parsed_answer.citations = _normalize_citations(
                list(parsed_answer.citations), docs
            )
        if writer is not None:
            await _dispatch_event(
                "citations",
                {"citations": _enrich_citations(parsed_answer.citations, docs)},
                writer=writer,
                config=config,
            )
            logger.info(
                "[PERF] citations-dispatch count=%d tail_content_ms=%.1f parse_ms=%.1f",
                len(parsed_answer.citations),
                tail_content_ms,
                (time.perf_counter() - t_parse_start) * 1000,
            )
    return {
        "full_response": full_response,
        "full_thought": full_thought,
        "last_metadata": last_metadata,
        "ttft_ms": ttft_ms,
        "first_token_ms": first_token_ms,
        "generate_ms": generate_ms,
        "parsed_answer": parsed_answer,
        "parse_failed": parse_failed,
        "truncated": truncated,
    }


# 최소 길이 재생성 판정용 패턴. 거절 답변과 인사/잡담은 짧아도 정상이므로
# 확장 재생성 대상에서 제외한다.
_ANSWER_REFUSAL_RE = re.compile(
    r"(?:확인할\s*수\s*없|관련\s*정보가\s*없|찾을\s*수\s*없|문서에\s*없|"
    r"직접적인\s*(?:설명|내용)은\s*없|cannot\s+find|not\s+mentioned|no\s+information)",
    re.IGNORECASE,
)
_SMALL_TALK_RE = re.compile(
    r"^\s*(?:안녕|반가|고마|감사|누구(?:니|세요)|너는|넌|hello|hi|hey|thanks|thank\s+you)",
    re.IGNORECASE,
)


async def generate(
    state: GraphState, config: RunnableConfig, *, writer: StreamWriter
) -> dict[str, Any]:
    """최종 답변을 생성합니다."""
    # PHASE 2: If grade_documents pre-started this generate speculatively, adopt
    # the already-warm task (replay its buffered events, return its result) so
    # the grade round-trip is hidden behind generation. Single LLM call, just
    # begun earlier — routing/answer quality unchanged. The speculative instance
    # itself skips adoption via its _is_speculative tag.
    _spec_fallback_replayed = False
    # Pin cache-write identity at entry (round-8 interrogate pin): a
    # session model/embedder swap mid-generation must not bind this
    # turn's answer to the new namespace.
    _entry_sid = _get_session_id(config)
    _entry_cfg = config.get("configurable", {}) if isinstance(config, dict) else {}
    _entry_llm = _entry_cfg.get("llm") if isinstance(_entry_cfg, dict) else None
    _turn_model = model_identity(_entry_llm) or query_cache_model(_entry_sid)
    _entry_emb = _entry_cfg.get("embedder") if isinstance(_entry_cfg, dict) else None
    _turn_embedder = model_identity(_entry_emb) or query_cache_embedder(_entry_sid)
    if not getattr(asyncio.current_task(), "_is_speculative", False):
        adoption = _adopt_speculative_generate(
            config, fingerprint=_spec_fingerprint(state)
        )
        if adoption is not None:
            spec_task, spec_buffer = adoption
            logger.info("[RAG] [SPEC] warm generate 채택 — speculative 결과 반환")
            # 버퍼를 즉시 재생해 첫 토큰 지연을 피한다. 태스크가 아직 도는
            # 동안 나중 이벤트는 같은 버퍼에 추가되므로 재생 순서가 유지된다.
            replayed = 0
            for ev in spec_buffer:
                await adispatch_custom_event(ev.name, ev.data, config=ev.config)
                replayed += 1
            # 재생 루프를 빠져나온 뒤 도착한 이벤트가 있으면 태스크 종료 후
            # 이어서 재생한다. 유실 없이 순서도 그대로다.
            spec_result: dict[str, Any] | None = None
            spec_failed = False
            try:
                spec_result = await spec_task
            except asyncio.CancelledError:
                # A cancelled speculative task falls back like a faulted
                # one; cancellation of the adopting caller itself must
                # still propagate.
                current = asyncio.current_task()
                if not (
                    spec_task.cancelled()
                    and current is not None
                    and current.cancelling() == 0
                ):
                    raise
                spec_failed = True
                logger.warning(
                    "[RAG] [SPEC] 채택한 투기 생성 취소됨 — 순차 생성 경로로 폴백"
                )
            except Exception:
                spec_failed = True
                logger.warning(
                    "[RAG] [SPEC] 채택한 투기 생성 실패 — 순차 생성 경로로 폴백",
                    exc_info=True,
                )
            if not spec_failed:
                assert spec_result is not None
                for ev in spec_buffer[replayed:]:
                    await adispatch_custom_event(ev.name, ev.data, config=ev.config)
                _deferred_cache: dict[str, Any] | None = getattr(
                    spec_task, "_spec_cache_payload", None
                )
                if _deferred_cache:
                    # The adopted answer is being served: the speculative
                    # generate deferred its cache write here (see the
                    # generate() cache-write site), so schedule it now and the
                    # cache warms exactly like a sequential turn's.
                    _schedule_query_cache_set(**_deferred_cache)
                return spec_result
            # Buffered partial tokens were already replayed to the user;
            # the fresh pass below appends to them. Flag the end-of-generate
            # answer_replace so consumers resets the live transcript to the
            # fresh final answer instead of showing PARTIAL+FRESH
            # (round-4 interrogate pin).
            _spec_fallback_replayed = replayed > 0

    # [TIMING] 쿼리당 버퍼를 로컬에 캡처 (재시도로 retrieve/grade가 재실행되어도 누적 유지)
    _query_timings = dict(_stage_timing_var.get({}))
    cfg = config.get("configurable", {})
    llm = cfg.get("llm")
    if not llm:
        _emit_query_timing(_query_timings)
        return {
            "response": "답변 생성 모델(LLM)이 준비되지 않았습니다. 모델 설정을 확인하거나 잠시 후 다시 시도해 주세요."
        }

    if writer is not None:
        await _dispatch_event(
            "graph_status",
            {"status": "답변 설계 및 생성 중..."},
            writer=writer,
            config=config,
        )
    # R1a-08: generate 진입 상태 로그는 단일 호출당 1회만 기록한다.
    # SessionManager.add_status_log(manager.py:1166-1167)가 연속 동일 로그를 중복 제거하므로
    # 노드 재실행이 발생해도 타임라인에 중복이 쌓이지 않는다. (retrieve/grade 재실행 로그는
    # T1/T4 소유 노드 영역 — 라우팅 결정 시점 로그로 개선하는 것은 별도 워크스트림)
    SessionManager.add_status_log(
        "문서 기반 답변 생성 시작", session_id=_get_session_id(config)
    )

    docs = get_state_attr(state, "relevant_docs") or []
    logger.info(f"[RAG] [GENERATE] 관련 문서 수: {len(docs) if docs else 0}")
    if docs:
        for i, d in enumerate(docs):
            logger.info(f"[RAG] [GENERATE] 문서 {i} 길이: {len(d.page_content)}")
    no_info_msg = "질문과 관련된 내용을 업로드된 문서에서 찾을 수 없습니다."
    if not docs and get_state_attr(state, "intent") != "general":
        logger.info("[RAG] [GENERATE] 관련 문서 없음 -> 사용자 안내 메시지 생성")
        if writer is not None:
            await _dispatch_event(
                "response_chunk", {"content": no_info_msg}, writer=writer, config=config
            )
        _emit_query_timing(_query_timings)
        return {"response": no_info_msg}

    # 쿼리 캐시 단축 경로: preprocess에서 is_cached=True로 라우팅된 경우.
    # LLM 스트리밍을 완전히 건너뛴다. cached path에는 relevant_docs가 없으므로
    # 바로 아래 인젝션/CTX 가드는 사실상 no-op라 안전이 보존된다.
    if get_state_attr(state, "is_cached"):
        cached_response = get_state_attr(state, "cached_response")
        if cached_response:
            logger.info("[RAG] [GENERATE] 캐시 응답 스트리밍 (LLM 미호출)")
            stored_citations = get_state_attr(state, "cached_citations", None)
            citations = _valid_enriched_citations(stored_citations)
            if docs:
                # Replay only citations that belong to the current corpus.
                # Legacy cache entries written under a superseded build's hash
                # can carry foreign doc_ids; the pinned-hash key fixes new
                # writes, membership filtering drops the old poisoned ones
                # whenever the corpus is known at replay time.
                valid_doc_ids = {_doc_stable_id(d) for d in docs}
                citations = [c for c in citations if c.get("doc_id") in valid_doc_ids]
            if writer is not None:
                if citations:
                    await _dispatch_event(
                        "citations",
                        {"citations": citations},
                        writer=writer,
                        config=config,
                    )
                await _dispatch_event(
                    "response_chunk",
                    {"content": cached_response},
                    writer=writer,
                    config=config,
                )
            _emit_query_timing(_query_timings)
            return {"response": cached_response, "citations": citations}
        # cached_response가 비어 있으면(오염된 캐시 항목 등) 정상 생성 경로로
        # 폴백하지 않고 빈 컨텍스트로 LLM을 호출하지 않도록 무정보 안내를 반환한다.
        # (Tier 2 방어: 기존 오염 캐시가 있어도 환각 생성 차단)
        logger.warning(
            "[RAG] [GENERATE] 캐시 히트이나 응답이 비어 있음 — 무정보 안내 반환"
        )
        if writer is not None:
            await _dispatch_event(
                "response_chunk",
                {"content": no_info_msg},
                writer=writer,
                config=config,
            )
        _emit_query_timing(_query_timings)
        return {"response": no_info_msg}

    # R4-04: 검색 청크 인젝션 패턴 스캔 — 발견된 청크는 컨텍스트에서 제외하고 경고를 남긴다.
    # 격리 결과도 R1a-03과 동일한 원칙으로 노드 반환을 통해 최종 상태에 반영한다.
    state_docs: list[Document] | None = None
    if docs:
        clean_docs, flagged_docs = _split_injection_docs(docs)
        if flagged_docs:
            metadata_only = sum(
                1
                for d in flagged_docs
                if not _matches_injection_pattern(_doc_content(d))
            )
            logger.warning(
                f"[RAG] [INJECTION] 프롬프트 인젝션 패턴 감지 → "
                f"{len(flagged_docs)}개 청크 격리 (총 {len(docs)}개 중, "
                f"메타데이터 전용 {metadata_only}개)"
            )
            SessionManager.add_status_log(
                "검색 문서 중 프롬프트 인젝션 패턴이 감지되어 답변 생성에서 제외되었습니다.",
                session_id=_get_session_id(config),
            )
            docs = clean_docs
            state_docs = clean_docs
        if not docs:
            logger.warning(
                "[RAG] [INJECTION] 전체 검색 문서가 인젝션 패턴으로 격리됨 — 안내 메시지 반환"
            )
            if writer is not None:
                await _dispatch_event(
                    "response_chunk",
                    {"content": no_info_msg},
                    writer=writer,
                    config=config,
                )
            _emit_query_timing(_query_timings)
            return {"response": no_info_msg, "relevant_docs": []}

    # [CTX 가드] num_ctx 대비 prompt 추정 토큰이 예산을 초과하면 rerank_score가 낮은
    # 문서부터 제거하여 컨텍스트 초과(overflow)를 방지합니다. (최소 2문서 유지)
    # R4-02: num_predict(출력 예산)를 예약한 후 85%만 입력에 허용한다.
    # 입력+출력 합계가 num_ctx를 넘지 않도록 상한을 계산하되, num_predict가
    # num_ctx 이상이면 출력 예약을 clamp해 입력 예산이 0이 되지 않게 한다.
    # O(n^2) 재포맷 방지를 위해 추출한 _apply_ctx_guard에서 문서 조각을 1회 렌더
    # 후 제거분만 재조립·재카운트하고, format_context는 사후 1회만 호출한다.
    # (R1a-03 원칙에 따라 트림 결과는 반환 dict로 전달)
    query = get_state_attr(state, "input") or ""

    # Phase 1.3: 구조화된 답변 출력을 위한 프롬프트 템플릿 사용.
    # CTX 가드는 실제 system 템플릿(structured_output)을 포함해 토큰을
    # 추정해야 하므로, 가드 호출 전에 템플릿을 먼저 확정한다.
    structured_prompt = PROMPT_TEMPLATES_CONFIG.get(
        "structured_output", ANALYSIS_PROTOCOL
    )
    prompt_version = PROMPT_TEMPLATES_CONFIG.get("version", "1.0")

    docs, context, removed = _apply_ctx_guard(
        docs, query, system_prompt=structured_prompt
    )
    if removed:
        state_docs = docs

    # 컨텍스트와 질문을 템플릿에 주입
    # JSON 스키마의 중호({})가 format() 플레이스홀더로 해석되지 않게 보호한다.
    # 모든 중괄호를 먼저 이스케이프한 뒤 두 플레이스홀더만 되돌려야 한다.
    # 플레이스홀더를 미리 한 번 더 이스케이프하면 {context}/{query}가
    # 세 겹으로 남아 주입된 값이 리터럴 중괄호로 감싸진다.
    safe_prompt = structured_prompt.replace("{", "{{").replace("}", "}}")
    safe_prompt = safe_prompt.replace("{{context}}", "{context}").replace(
        "{{query}}", "{query}"
    )
    formatted_prompt = safe_prompt.format(context=context, query=query)

    # B8: verify → regenerate 재시도 시 이전 검증 실패 사유를 프롬프트에 주입한다.
    # 사유가 없으면(정상 경로) formatted_prompt를 건드리지 않아 byte-identical 유지.
    verification_issues = get_state_attr(state, "verification_issues", None)
    if verification_issues:
        issue_lines = "\n".join(f"- {issue}" for issue in verification_issues)
        issues_section = (
            "이전 답변이 아래 사유로 검증 실패했습니다. "
            "위 사유를 해결하여 다시 답변하십시오:\n"
            f"{issue_lines}"
        )
        formatted_prompt = f"{formatted_prompt}\n\n[{issues_section}]"

    sys_msg = SystemMessage(content=formatted_prompt)
    human_msg = HumanMessage(
        content=GENERATE_PROMPT_CONFIG.get(
            "human_message",
            "Think step by step, then output ONLY the JSON object.",
        )
    )

    regen_cfg = GENERATION_VALIDATION_CONFIG
    budget_chars = int(regen_cfg.get("over_budget_chars", 600))
    regen_floor = int(regen_cfg.get("regen_floor_chars", 450))
    min_answer_chars = int(regen_cfg.get("min_answer_chars", 0))
    # 목표치에 근접한 답변(예: 700/800자)까지 재생성하면 20~50초를 낭비한다.
    # ratio 게이트로 "명백히 짧은" 답변만 확장 재생성한다.
    short_regen_threshold = int(
        min_answer_chars * float(regen_cfg.get("regen_short_ratio", 1.0))
    )
    regen_num_predict_raw = regen_cfg.get("regen_num_predict")
    regen_num_predict = int(regen_num_predict_raw) if regen_num_predict_raw else None
    _generate_op = _enter_stage(OperationType.LLM_INFERENCE)
    _generate_op.__enter__()

    pass_writer: StreamWriter | None = writer
    current_sys_msg = sys_msg
    current_human_msg = human_msg
    passes: list[dict[str, Any]] = []
    regen_reason = ""
    for attempt in (1, 2):
        result_pass = await _generate_pass(
            llm=llm,
            sys_msg=current_sys_msg,
            human_msg=current_human_msg,
            prompt_version=prompt_version,
            config=config,
            writer=pass_writer,
            attempt=attempt,
            docs=docs,
            num_predict=regen_num_predict if attempt == 2 else None,
        )
        passes.append(result_pass)
        # [TIMING 구간 정의 — 단일 정본] generate_total_ms는 전 패스 합산,
        # ttft_ms/first_token_ms는 passes[0]만(사용자 체감 첫 토큰 시점).
        _query_timings["generate_total_ms"] = (
            _query_timings.get("generate_total_ms", 0.0) + result_pass["generate_ms"]
        )
        if attempt == 1:
            _query_timings["ttft_ms"] = float(result_pass["ttft_ms"] or 0.0)
            _query_timings["first_token_ms"] = float(
                result_pass["first_token_ms"] or 0.0
            )
        if attempt >= 2:
            break
        pass_text = result_pass["parsed_answer"].final_answer
        corrective = ""
        if result_pass["parse_failed"] and bool(
            regen_cfg.get("regen_on_invalid", False)
        ):
            regen_reason = "invalid_json"
            corrective = (
                "이전 출력은 JSON 파싱에 실패했습니다. 값 안의 큰따옴표와 줄바꿈을 "
                "반드시 이스케이프하여 유효한 JSON 객체 하나만 출력하십시오."
            )
        elif (
            bool(regen_cfg.get("regen_on_over_budget", False))
            and len(pass_text) > budget_chars
            and len(pass_text) >= regen_floor
        ):
            regen_reason = "over_budget"
            corrective = (
                f"이전 답변은 {len(pass_text)}자로 예산({budget_chars}자)을 초과했습니다. "
                f"핵심 수치와 인용을 유지하며 {budget_chars}자 이내로 압축하십시오. "
                f"{regen_floor}자 미만으로는 줄이지 마십시오."
            )
        elif (
            bool(regen_cfg.get("regen_on_short", False))
            and min_answer_chars > 0
            and 100 <= len(pass_text) < short_regen_threshold
            and docs
            and not _ANSWER_REFUSAL_RE.search(pass_text)
            and not _SMALL_TALK_RE.search(query)
            and not (
                bool(regen_cfg.get("regen_skip_keyword", False))
                and is_term_lookup_query(query)
            )
        ):
            regen_reason = "under_budget"
            corrective = (
                f"이전 답변은 {len(pass_text)}자로 목표 최소({min_answer_chars}자)에 "
                "미달했습니다. 제공된 [Context]의 근거를 더 구체적으로 설명하십시오. "
                "각 근거의 의미, 수치, 비교, 한계를 2~4개 문단으로 나누어 "
                f"{min_answer_chars}~{budget_chars}자로 작성하고 citations[]를 "
                "유지하십시오. 새로운 사실을 지어내지 마십시오."
            )
        if not corrective:
            break
        logger.info(
            f"[RAG] [GENERATE] 재생성 패스: 사유={regen_reason} "
            f"(chars={len(pass_text)} budget={budget_chars})"
        )
        if writer is not None and bool(regen_cfg.get("emit_regen_status", True)):
            await _dispatch_event(
                "graph_status",
                {"status": "답변을 보강하는 중..."},
                writer=writer,
                config=config,
            )
        current_human_msg = HumanMessage(
            content=f"{current_human_msg.content}\n\n[{corrective}]"
        )
        pass_writer = None
    _generate_op.__exit__(None, None, None)

    def _pass_text(pass_result: dict[str, Any]) -> str:
        answer = pass_result.get("parsed_answer")
        return ((answer.final_answer if answer else "") or "").strip()

    def _pass_failed(pass_result: dict[str, Any]) -> bool:
        """패스가 구조적으로 실패했는지 (파싱 실패·절단·빈 본문)."""
        return (
            bool(pass_result.get("parse_failed"))
            or bool(pass_result.get("truncated"))
            or not _pass_text(pass_result)
        )

    def _pass_degraded(pass_result: dict[str, Any]) -> bool:
        """사용자에게 그대로 내보내기 어려운 출력인지 (실패 + 거절 폴백)."""
        return _pass_failed(pass_result) or bool(
            _ANSWER_REFUSAL_RE.search(_pass_text(pass_result))
        )

    # 재생성 패스가 실패/절단/거절 폴백이면 1차 패스를 유지한다. 2차 패스가
    # 망가졌을 때 정상 1차 답변(및 그 인용)을 버리던 회귀를 막는다.
    selected = passes[-1]
    regen_rejected = False
    if len(passes) > 1 and _pass_degraded(selected):
        first_pass = passes[0]
        if not _pass_degraded(first_pass):
            logger.warning(
                "[RAG] [GENERATE] 재생성 결과 폐기 — 1차 패스 유지 "
                "(parse_failed=%s, truncated=%s, chars=%d)",
                bool(selected.get("parse_failed")),
                bool(selected.get("truncated")),
                len(_pass_text(selected)),
            )
            selected = first_pass
            regen_rejected = True

    last = selected
    full_response = str(last["full_response"])
    full_thought = str(last["full_thought"])
    last_metadata = dict(last["last_metadata"])
    parsed_answer = last["parsed_answer"]
    parse_failed = bool(last["parse_failed"])
    truncated = bool(last.get("truncated"))
    # 인용 fail-closed 정규화: int 인덱스→stable_id 매핑, 알 수 없는 id 드롭.
    if parsed_answer is not None and getattr(parsed_answer, "citations", None):
        try:
            parsed_answer.citations = _normalize_citations(
                list(parsed_answer.citations), docs
            )
        except Exception:
            logger.warning("[RAG] [GENERATE] 인용 정규화 중 예외 — 원본 유지")
    generate_ms = float(sum(float(p["generate_ms"]) for p in passes))
    ttft_ms: float | None = passes[0]["ttft_ms"]
    first_token_ms: float | None = passes[0]["first_token_ms"]

    input_tokens = last_metadata.get("prompt_eval_count", 0)
    output_tokens = last_metadata.get("eval_count", 0)
    final_text = parsed_answer.final_answer if parsed_answer else full_response
    echo_detected = _has_echo(final_text)
    over_budget_chars = int(GENERATION_VALIDATION_CONFIG.get("over_budget_chars", 600))
    over_budget = len(final_text) > over_budget_chars
    if echo_detected or over_budget:
        logger.info(
            "[RAG] [GENERATE] 출력 검증 플래그: "
            f"echo_detected={echo_detected} over_budget={over_budget} "
            f"(chars={len(final_text)} budget={over_budget_chars})"
        )
    result: dict[str, Any] = {
        "response": parsed_answer.final_answer if parsed_answer else full_response,
        "thought": full_thought,
        # CTX 재사용: 가드가 만든 context를 상태 채널에 기록해 verify/aquery가
        # 동일 docs를 재렌더·재해시하지 않도록 한다 (쿼리당 3중 렌더 → 1회).
        "context": context,
        "context_fingerprint": _docs_fingerprint(docs),
        "citations": _enrich_citations(parsed_answer.citations, docs)
        if parsed_answer
        else [],
        "confidence": parsed_answer.confidence if parsed_answer else 0.0,
        "prompt_version": prompt_version,
        "parse_failed": parse_failed,
        "echo_detected": echo_detected,
        "over_budget": over_budget,
        "regenerated": regen_reason if len(passes) > 1 and not regen_rejected else "",
        # R1a-05: response_metadata 등 임의 객체가 섞이면 체크포인트 전체가 pickle로
        # 강등되는 경로를 차단하기 위해 순수 타입만 저장한다.
        "performance": _sanitize_channel_value(
            {
                **last_metadata,
                "input_token_count": input_tokens,
                "output_token_count": output_tokens,
                "relevant_docs_count": len(docs),
                "ttft_ms": ttft_ms or 0.0,
                "first_token_ms": first_token_ms or 0.0,
                "generate_ms": generate_ms,
                "parse_failed": parse_failed,
                "truncated": truncated,
                "echo_detected": echo_detected,
                "over_budget": over_budget,
                "regenerated": regen_reason
                if len(passes) > 1 and not regen_rejected
                else "",
            }
        ),
    }
    # R1a-03: CTX 트림/인젝션 격리로 LLM이 실제로 본 문서 목록이 상태와 다르면
    # 반환을 통해 overwrite 리소스로 최종 상태에 반영한다. 변경이 없으면 건드리지
    # 않아 retrieve가 전달한 기존 상태를 보존한다.
    if state_docs is not None:
        result["relevant_docs"] = state_docs

    # 재생성 2차 패스는 pass_writer=None이라 토큰이 스트리밍되지 않는다. 1차
    # 패스 본문이 이미 UI에 그려졌으므로, 확정 본문을 replace 이벤트로 보내
    # 소비자가 라이브 텍스트를 최종 답변으로 교체하게 한다. (aquery는 writer가
    # 없어 상태의 response를 그대로 사용한다.)
    if (
        (
            len(passes) > 1
            or parse_failed
            or _spec_fallback_replayed
            or get_state_attr(state, "verification_issues", None)
        )
        and writer is not None
        and result["response"]
    ):
        await _dispatch_event(
            "answer_replace",
            {
                "content": result["response"],
                "citations": result["citations"],
                "regenerated": result["regenerated"],
            },
            writer=writer,
            config=config,
        )

    # 쿼리 응답 캐시 저장 (선택적 opt-in). 캐시 히트 경로가 아니라 이번에 새로
    # 생성한 경우에만 저장한다. 쓰기는 크리티컬 패스 밖으로 예약한다.
    # 재생성 결과가 폐기됐거나 출력이 절단된 경우는 캐시에 남기지 않는다
    # (이후 동일 질의에 오염된 답변이 재사용되는 것을 막는다).
    if (
        not get_state_attr(state, "is_cached")
        and not regen_rejected
        and not truncated
        and bool(str(result["response"]).strip())
    ):
        # Bind the write to the build this query ran against when prepare
        # pinned it (config carrier wins), falling back to the session hash
        # only when there is no pin. The pinned hash is authoritative so a
        # concurrent upload cannot rebind an in-flight query's answer to the
        # wrong document hash.
        sid = _get_session_id(config)
        file_hash = _config_file_hash(config) or SessionManager.get(
            "file_hash", session_id=sid, default=None
        )
        _cache_kwargs = {
            "query": get_state_attr(state, "input", "") or "",
            "response": result["response"],
            "confidence": safe_score(result.get("confidence", 0.0)),
            "file_hash": file_hash or "",
            "model": _turn_model,
            "embedder": _turn_embedder,
            "citations": result["citations"],
            # [최적화-01] preprocess가 선계산한 순수 쿼리 벡터를 저장에도 재사용해
            # 세맨틱 저장 시 재임베딩(Ollama HTTP)을 제거하고, 조회 경로와 동일한
            # 임베딩 텍스트를 보장한다.
            "query_embedding": get_state_attr(state, "query_embedding"),
        }
        _current = asyncio.current_task()
        if _current is not None and getattr(_current, "_is_speculative", False):
            # Speculative execution: grade may still abandon this answer
            # (route=transform), and a DONE task cannot be un-run. Defer the
            # cache write to the adopting generate node so only a served
            # answer is ever cached (interrogate 2026-12-23: the abandoned
            # spec answer was persisted and replayed on the next identical
            # query without retrieval/grade/verify).
            _current._spec_cache_payload = _cache_kwargs  # type: ignore[attr-defined]
        else:
            _schedule_query_cache_set(**_cache_kwargs)

    _emit_query_timing(_query_timings)
    return result
