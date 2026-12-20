"""검색 노드 단일 진원 (Phase 2A 병합).

구 ``_preprocess`` (의도 분류 + 쿼리 캐시 확인)와
구 ``_retrieve`` (하이브리드 검색 + 리랭킹 + 문맥 보강)를 흡수했다.
노드 I/O 스키마(반환 dict 키)는 변경 없이 유지하며,
구경로는 alias shim으로 유지한다.
"""

import asyncio
import contextlib
import copy
import logging
import re
import time
from collections.abc import Awaitable
from typing import Any, cast

from langchain_core.callbacks.manager import adispatch_custom_event
from langchain_core.documents import Document
from langchain_core.runnables import RunnableConfig
from langgraph.types import StreamWriter

from api.schemas import AggregatedSearchResult, GraphState
from common.config import (
    GRADING_CONFIG,
    OLLAMA_NUM_CTX,
    QUERY_CACHE_ENABLED,
    QUERY_CACHE_MIN_CONF,
    QUERY_CONDENSATION_CONFIG,
)
from common.constants import is_reference_section
from common.query_signals import (
    is_context_dependent,
    is_greeting_only,
    is_keyword_heavy_query,
    is_semantic_heavy_query,
)
from common.utils import doc_stable_id
from core.graph._graph_core import (
    _add_stage_ms,
    _config_file_hash,
    _ensure_query_cache_embedder,
    _enter_stage,
    _get_session_id,
    _is_valid_query_cache_value,
    _query_cache_key,
    _reset_stage_timings,
    _safe_score,
    _valid_enriched_citations,
    get_state_attr,
    query_cache_embedder,
    query_cache_model,
)
from core.session import SessionManager
from services.monitoring.performance_monitor import OperationType
from services.optimization.caching_optimizer import get_cache_manager

logger = logging.getLogger(__name__)


# ============================================================================
# _preprocess 섹션 — 의도 분류 및 캐시 확인 노드 (pure move)
# ============================================================================


async def _precompute_query_embedding(
    config: RunnableConfig, query: str
) -> list[float] | None:
    """FAISS 리트리버 임베더로 쿼리 벡터를 1회 선계산한다 (L2 정규화).

    [최적화-01] 이전에는 세맨틱 캐시 조회가 네임스페이스 키
    ``f"{file_hash}:{model}:{query}"`` 를, retrieve 노드가 순수 쿼리를 각각 임베딩해
    쿼리당 Ollama HTTP 라운드트립이 2회 직렬 발생했다. 여기서 순수 쿼리 벡터를
    한 번만 만들어 캐시 조회와 retrieve가 공유한다.

    ``embed_faiss_query_vector`` 는 VectorStoreRetriever가 아니면 ``None``을
    반환하므로 테스트 대역/미구성 경로에서는 자연히 비활성화된다. 반환값은
    체크포인트 직렬화를 위해 순수 ``list[float]`` 로 변환한다.
    """
    cfg = config.get("configurable", {}) if config else {}
    faiss = cfg.get("faiss_retriever")
    if faiss is None:
        return None
    try:
        from core.retriever_factory import embed_faiss_query_vector

        vec = await asyncio.to_thread(embed_faiss_query_vector, faiss, query)
    except Exception as e:
        logger.debug(f"[RAG] [CACHE] 쿼리 벡터 선계산 실패 — 기존 경로 폴백: {e}")
        return None
    if vec is None:
        return None
    return [float(x) for x in vec]


# --- query condensation (맥락 의존 후속 질의 → 독립 질의) -------------------
# 게이트는 common.query_signals.is_context_dependent 단일 소유권이다 (인라인
# 지시어 패턴 금지). 압축 실패는 원문 쿼리 폴백 — 검색을 절대 차단하지 않는다.

# 압축 결과 상한: 독립 질의가 이보다 길면 프롬프트 팽창 신호이므로 절단한다.
_CONDENSED_QUERY_MAX_CHARS = 500


def _parse_condensed_query(text: str) -> str:
    """LLM 압축 출력에서 첫 비어 있지 않은 줄을 따옴표 벗겨 반환한다."""
    for line in text.splitlines():
        candidate = line.strip().strip("\"'").strip()
        if candidate:
            return candidate[:_CONDENSED_QUERY_MAX_CHARS]
    return ""


def _recent_history_lines(sid: str, current_query: str) -> str:
    """최근 대화 턴을 'User:/Assistant:' 텍스트 블록으로 조립한다.

    현재 턴의 user 메시지(제출 경로가 그래프 호출 전에 추가)는 제외한다.
    msg_type="general"만 대화로 본다 (build_error/build_progress/system
    메시지는 대화가 아니다 — 폐지된 _get_recent_history와 동일 필터).
    """
    limit = int(QUERY_CONDENSATION_CONFIG.get("max_history_messages", 6))
    max_chars = int(QUERY_CONDENSATION_CONFIG.get("max_content_chars", 400))
    if limit <= 0:
        return ""
    raw = SessionManager.get_messages(session_id=sid)
    pairs = [
        m
        for m in raw
        if m.get("msg_type") == "general"
        and m.get("role") in ("user", "assistant")
        and str(m.get("content") or "").strip()
    ]
    current = current_query.strip()
    while (
        pairs
        and pairs[-1].get("role") == "user"
        and str(pairs[-1].get("content") or "").strip() == current
    ):
        pairs.pop()
    pairs = pairs[-limit:]
    lines: list[str] = []
    for m in pairs:
        who = "User" if m.get("role") == "user" else "Assistant"
        content = str(m.get("content") or "").strip().replace("\n", " ")
        if len(content) > max_chars:
            content = content[:max_chars] + "..."
        lines.append(f"{who}: {content}")
    return "\n".join(lines)


async def _condense_with_history(
    llm: Any,
    sid: str,
    query: str,
    *,
    config: RunnableConfig,
    writer: StreamWriter | None,
) -> str:
    """맥락 의존 후속 질의를 대화 히스토리 기반 독립 질의로 압축한다.

    LLM 없음/히스토리 비어 있음/호출 실패/출력 이상 시 원문 쿼리를 반환한다
    (폴백도 무음은 아니다 — 경고 로그를 남긴다). 압축 성공 시 raw→condensed를
    INFO 로그로 관측 가능하게 한다.
    """
    if llm is None:
        return query
    history = _recent_history_lines(sid, query)
    if not history:
        return query
    system = QUERY_CONDENSATION_CONFIG.get("system_message", "")
    template = QUERY_CONDENSATION_CONFIG.get("human_message_template", "")
    if not template:
        return query
    try:
        prompt = (
            f"{system}\n\n{template.format(history=history, query=query)}"
            if system
            else template.format(history=history, query=query)
        )
    except (KeyError, IndexError, ValueError) as e:
        logger.warning(
            f"[RAG] [PREPROCESS] 압축 프롬프트 조립 실패 — 원문 쿼리 사용: {e}"
        )
        return query
    if writer is not None:
        with contextlib.suppress(Exception):
            await adispatch_custom_event(
                "graph_status",
                {"status": "질의를 맥락에 맞게 재구성 중..."},
                config=config,
            )
    try:
        from core.model_loader import ModelManager

        async with ModelManager.inference_session():
            cond_llm = (
                llm.bind(
                    reasoning=False,
                    # num_ctx를 함께 넘겨야 한다: ChatOllama는 options가 주어지면
                    # 인스턴스 필드를 병합하지 않으므로, 생략 시 Ollama가 기본
                    # 컨텍스트로 모델을 리로드하고 다음 grade/generate(10240)가
                    # 다시 리로드해 후속 질의마다 프리웜이 무효화된다.
                    options={
                        "num_ctx": OLLAMA_NUM_CTX,
                        "think": False,
                        "num_predict": int(
                            QUERY_CONDENSATION_CONFIG.get("num_predict", 256)
                        ),
                        "temperature": float(
                            QUERY_CONDENSATION_CONFIG.get("temperature", 0.0)
                        ),
                    },
                )
                if hasattr(llm, "bind")
                else llm
            )
            result = await cond_llm.ainvoke(prompt)
        text = result.content if hasattr(result, "content") else str(result)
        condensed = _parse_condensed_query(str(text))
        if condensed and condensed != query.strip():
            logger.info("[RAG] [PREPROCESS] 질의 압축: %r -> %r", query, condensed)
            return condensed
        return query
    except Exception as e:
        logger.warning(f"[RAG] [PREPROCESS] 질의 압축 실패 — 원문 쿼리 사용: {e}")
        return query


async def preprocess(
    state: GraphState, config: RunnableConfig, *, writer: StreamWriter
) -> dict[str, Any]:
    """의도 분류, 맥락 의존 질의 압축, 캐시 확인을 수행합니다."""
    # [TIMING] 매 쿼리 시작 시 스테이지 누적 버퍼 초기화 (preprocess는 항상 최초 실행)
    _reset_stage_timings()
    _preprocess_op = _enter_stage(OperationType.QUERY_PROCESSING)
    _preprocess_op.__enter__()
    _preprocess_start = time.perf_counter()
    query = get_state_attr(state, "input", "").strip()
    logger.info(f"[RAG] [PREPROCESS] 입력 질의: '{query}'")

    from common.config import DYNAMIC_WEIGHTING_CONFIG, ENSEMBLE_WEIGHTS

    # 1. 의도 분류 및 동적 가중치 결정
    weights = {"bm25": ENSEMBLE_WEIGHTS[0], "faiss": ENSEMBLE_WEIGHTS[1]}
    intent = "rag"

    if is_greeting_only(query):
        intent = "general"
        logger.info("[RAG] [PREPROCESS] 일상 대화(General) 의도 감지")

    if DYNAMIC_WEIGHTING_CONFIG.get("enabled", True):
        is_keyword_heavy = is_keyword_heavy_query(query)
        is_semantic_heavy = is_semantic_heavy_query(query)

        # BLEND_DECISION (F1 Task 4, strict 3-way — minimal path): no [0.6, 0.4]
        # blend branch exists here on purpose. Dual-match (both signals) falls
        # through to the static ENSEMBLE_WEIGHTS default [0.4, 0.6]. The fix for
        # the measurement-loop defect belongs report-side
        # (scripts/evaluation/repro_h3_weights.py): the old report simulated a
        # blend this path can never emit. Dual-match tie-break is owned by Task
        # 5/F2 — do not add a blend here without updating that decision.
        # F2 log-only signal: dual-match emits a LOGGED, asserted outcome
        # (dual_match_fallthrough log line + state flag) while the routing
        # emission stays at the [0.4, 0.6] default — observability only.
        if is_keyword_heavy and not is_semantic_heavy:
            kw_w = DYNAMIC_WEIGHTING_CONFIG.get("keyword_weight", 0.8)
            weights = {"bm25": kw_w, "faiss": round(1.0 - kw_w, 1)}
            logger.info(f"[RAG] [PREPROCESS] 키워드 중심 질의 판단 (BM25: {kw_w})")
        elif is_semantic_heavy and not is_keyword_heavy:
            sm_w = DYNAMIC_WEIGHTING_CONFIG.get("semantic_weight", 0.8)
            weights = {"bm25": round(1.0 - sm_w, 1), "faiss": sm_w}
            logger.info(f"[RAG] [PREPROCESS] 의미 중심 질의 판단 (FAISS: {sm_w})")
        elif is_keyword_heavy and is_semantic_heavy:
            # F2 log-only dual-match signal — routing emission UNCHANGED
            # (static default [0.4, 0.6] already in weights); no tie-break.
            # Log-only on purpose: a state flag would need a GraphState schema
            # key, whose exact-set snapshot test must stay untouched.
            logger.info(
                "[RAG] [PREPROCESS] dual_match_fallthrough — keyword+semantic "
                "dual-match, default 가중치 유지 "
                f"(BM25: {weights['bm25']}, FAISS: {weights['faiss']})"
            )

    _preprocess_ms = (time.perf_counter() - _preprocess_start) * 1000
    _add_stage_ms("preprocess_ms", _preprocess_ms)
    _preprocess_op.__exit__(None, None, None)

    # 쿼리 응답 캐시 조회 (선택적 opt-in). 세션에 활성 인덱싱 문서가 있을 때만
    # 후보군으로 삼는다 — 문서 없는 세션의 캐시 히트는 부정확하므로 무시한다.
    is_cached = False
    cached_response: str | None = None
    cached_citations: list[dict[str, Any]] | None = None
    # [최적화-04] 캐시 조회·retrieve가 공유할 선계산 쿼리 벡터. 쿼리 캐시
    # 활성화 여부와 무관하게 문서 기반 질의(intent != "general")라면 전처리
    # 단계에서 1회 선계산하여 후속 검색 노드가 재임베딩 없이 즉시 FAISS/BM25를
    # 병렬 착수하도록 한다.
    query_embedding: list[float] | None = None

    sid = _get_session_id(config)
    # Prefer the hash this query was pinned to (config carrier); the session
    # hash is only a fallback and may already belong to a newer upload by the
    # time we look up — the pinned hash wins when both exist (round-13 pin).
    file_hash = _config_file_hash(config) or SessionManager.get(
        "file_hash", session_id=sid, default=None
    )
    has_doc = bool(file_hash)

    # [CONTEXT] 맥락 의존 후속 질의를 독립 질의로 압축한다 (query condensation).
    # 파이프라인은 쿼리당 무상태다 — chat_history 채널은 operator.add 누적
    # 버그로 폐지됐고(test_checkpoint_thread_cleanup이 부재를 고정), 대명사
    # 질의("그거 더 설명해줘")는 원문만 검색돼 맥락이 유실됐다. 분류는
    # query_signals.is_context_dependent 단일 소유권에 위임하고, 압축 결과는
    # `input` 채널을 덮어써 retrieve/grade/generate와 쿼리 캐시 쓰기 경로
    # (_generate가 state["input"] 사용)가 동일 키를 공유하게 한다. LLM 없음/
    # 실패는 원문 폴백이라 기존 무상태 동작과 완전히 동일하다.
    effective_query = query
    if intent != "general" and QUERY_CONDENSATION_CONFIG.get("enabled", True):
        cfg = config.get("configurable", {}) if config else {}
        if is_context_dependent(query):
            effective_query = await _condense_with_history(
                cfg.get("llm"), sid, query, config=config, writer=writer
            )

    if has_doc and intent != "general":
        query_embedding = await _precompute_query_embedding(config, effective_query)

    if QUERY_CACHE_ENABLED and has_doc:
        await _ensure_query_cache_embedder()
        try:
            # D17 — cache key namespaced by file_hash so cross-document queries
            # can't collide; the model segment prevents cross-model answer reuse.
            # The condensed query keys the cache (when condensation fired) so
            # the same raw follow-up under a different conversation context
            # cannot reuse another context's answer; the write path in
            # _generate reads state["input"], which carries the same value.
            cache_key = _query_cache_key(
                file_hash,
                effective_query,
                query_cache_model(sid),
                query_cache_embedder(sid),
            )
            # [최적화-01] 선계산 벡터를 주입해 내부 재임베딩(네임스페이스 키
            # 대상 HTTP)을 원천 차단한다. None이면 기존 계약대로 내부 임베딩.
            cached = await get_cache_manager().get(
                cache_key,
                use_semantic=True,
                query_embedding=query_embedding,
            )
        except Exception as e:
            logger.warning(f"[RAG] [CACHE] 조회 실패 — 우회: {e}")
            cached = None
        # 빈 응답·신뢰도 미달·버전 불일치(구 스키마·위조)는 미스.
        if isinstance(cached, dict) and _is_valid_query_cache_value(
            cached, QUERY_CACHE_MIN_CONF
        ):
            response = cached["response"]
            is_cached = True
            cached_response = response
            citations = cached.get("citations")
            if isinstance(citations, list):
                cached_citations = _valid_enriched_citations(citations)
            intent = "general"  # 라우터가 generate로 단축 라우팅
            logger.info("[RAG] [PREPROCESS] 쿼리 캐시 히트 — generate 단축 경로")

    return {
        "intent": intent,
        # [CONTEXT] 압축이 발화한 턴은 독립 질의로 채널을 갱신한다 (미발화
        # 턴은 원문과 동일 값 — 무상태 회귀 없음). 선언된 input 채널이라
        # 스키마 커버리지 게이트의 부분집합 계약을 만족한다.
        "input": effective_query,
        "is_cached": is_cached,
        "cached_response": cached_response,
        "cached_citations": cached_citations,
        "search_weights": weights,
        # [최적화-01] retrieve 노드가 재임베딩 없이 재사용할 선계산 쿼리 벡터.
        "query_embedding": query_embedding,
        # 초단문 쿼리(<5자)는 그레이더 과해석(오타/타 문서에서의 환각) 위험이 커
        # strict 모드로 다룬다. grade_documents에서 활용한다. 압축이 발화한
        # 턴은 검색에 실제로 쓰이는 질의 길이를 본다 (모호 해소 후 strict 대상
        # 아님).
        "short_query": len(effective_query) < 5,
        # 턴 시작 시 이전 턴의 재작성 쿼리 잔재 제거 (reset_or_append 리듀서의 리셋 신호)
        "search_queries": [],
        # 턴 시작 시 이전 턴의 검색 문서 잔재 제거 (B7: retrieve_and_rerank/grade가
        # 이 키를 턴 간 누적/유지해 문서 없음 턴에서 이전 턴 문서가 프롬프트로 새는
        # cross-turn state leakage 방지). 빈 리스트로 교체해 격리한다.
        "relevant_docs": [],
        # Turn-start citation reset (round-12 pin): without it, a no-info
        # turn (zero docs, early generate return) inherits the previous
        # turn's citations channel verbatim.
        "citations": [],
        "retry_count": 0,
        # reset_or_add 리듀서에 0을 내려보내 이전 턴의 검증 재생성 예산을
        # 리셋한다. 생략하면 체크포인트의 1이 남아 다음 턴 자가 교정이 멈춘다.
        "regeneration_count": 0,
        # 리듀서가 없는 채널이므로 키를 생략하면 이전 턴의 실패 사유가
        # 체크포인트에 남아 다음 질문의 generate 프롬프트에 주입된다.
        "verification_issues": None,
        # Tier1 P0-1: 이전 턴 출력 채널 잔재 제거. 캐시 히트·단축 라우팅 경로에서
        # generate가 실행되지 않으면 구 response/thought/context가 그대로 남아
        # 새 답변에 이전 턴 인용 컨텍스트가 혼입된다. 선언된 채널만 리셋한다.
        "response": None,
        "thought": None,
        "context": None,
        "context_fingerprint": None,
    }


# ============================================================================
# _retrieve 섹션 — 문서 검색 및 재순위화 노드 (pure move)
# ============================================================================

# 최종 컨텍스트에서 유지할 섹션의 최소 길이 임계값(문자 수).
# 이 값보다 짧은 섹션은 "저정보 파편"일 때만 제외한다. 길이만으로 무조건
# 제거하면 "671B", "1.76T", 표 셀처럼 질문의 정답인 단답까지 사라져
# "문서에 없습니다" 오답을 유발하므로, 내용 인지 판정을 함께 사용한다.
_MIN_CONTEXT_SECTION_LEN = 50

# 저정보 파편 판정용 패턴.
# - 마크다운 헤더 라인("# 제목")만 있는 조각
# - "3.", "3.1", "-" 처럼 번호/불릿만 있는 조각
# - 공백/구두점/기호만 있는 조각
_RE_SHORT_HEADER = re.compile(r"^\s*#{1,6}\s+")
_RE_ONLY_NUMBERING = re.compile(r"^\s*(?:\d+(?:\.\d+)*\.?|[-*+])\s*$")
_RE_LOW_INFO = re.compile(r"^[\W_]+$", re.UNICODE)
_RE_MEANINGFUL_WORD = re.compile(r"[A-Za-z]{2,}|[\uac00-\ud7a3]+|[\u4e00-\u9fff]")

# 참고문헌/부록 청크는 본문 질의를 밀어낸다 (CM3 논문 p14-20이 실측 사례).
# section_path 자체가 references/bibliography일 때만 판정한다
# (common.constants.is_reference_section 단일 진원).
_MIN_BODY_CANDIDATES = int(GRADING_CONFIG.get("grade_top_n", 5))


def _section_title(section: str) -> str:
    """Return the trailing section title from a ``section_path``-style value."""
    return section.rsplit(">", 1)[-1].strip()


def _is_informative_short(content: str, section: str = "") -> bool:
    """50자 미만 청크가 보존할 가치가 있는지 내용 기반으로 판정한다.

    숫자를 포함하면("671B", "1.76T", 표 수치) 정답일 가능성이 높으므로
    보존한다. 숫자가 없어도 2자 이상의 영문/한글/한자 단어가 있으면
    ("CM3", "MoE" 등) 보존한다. 헤더/번호/기호만 있는 파편만 드롭한다.
    """
    text = (content or "").strip()
    if not text:
        return False
    # Judge the body after any leading header lines (round-2 interrogate
    # pin): a header prefix alone used to drop "# Results\n671B" even
    # though the short answer follows the header.
    body = text
    while True:
        header_match = _RE_SHORT_HEADER.match(body)
        if header_match is None:
            break
        newline_at = body.find("\n", header_match.start())
        if newline_at == -1:
            # Same-line header+answer ("# Results 671B" — the chunker joins
            # sentences with spaces). Prefer chunk provenance over guessing
            # which words are title words; without provenance, preserve only
            # a lower-case final token after a title-cased header.
            remainder = body[header_match.end() :].strip()
            title = _section_title(section)
            title_match = (
                re.match(rf"^{re.escape(title)}(?:\s+|$)", remainder, re.IGNORECASE)
                if title
                else None
            )
            if title_match is not None:
                body = remainder[title_match.end() :].strip()
            else:
                tokens = remainder.split(" ")
                # Without provenance, "# Results accuracy" and "# only
                # header" have the same shape. Preserve a lower-case final
                # token after a title-cased header as the likely answer;
                # otherwise keep the old conservative title-word behavior.
                if (
                    len(tokens) > 1
                    and re.fullmatch(r"[A-Z][A-Za-z]*", tokens[0] or "")
                    and re.fullmatch(r"[a-z]+", tokens[-1] or "")
                ):
                    body = tokens[-1]
                else:
                    idx = 0
                    while idx < len(tokens) and re.fullmatch(
                        r"[A-Za-z]+|[\uac00-\ud7a3]+|\d+[.]?", tokens[idx] or ""
                    ):
                        idx += 1
                    body = " ".join(tokens[idx:]).strip()
            break
        body = body[newline_at + 1 :].lstrip()
        if not body:
            break
    if not body:
        return False
    if _RE_ONLY_NUMBERING.match(body):
        return False
    if _RE_LOW_INFO.match(body):
        return False
    if re.search(r"[0-9]", body):
        return True
    return bool(_RE_MEANINGFUL_WORD.search(body))


def _filter_min_section_len(docs: list[Document]) -> list[Document]:
    """최종 컨텍스트에서 저정보 초단문 섹션만 제거합니다.

    정책:
    - 길이 >= ``_MIN_CONTEXT_SECTION_LEN``(50자): 항상 유지.
    - 길이 < 50자: ``_is_informative_short`` 가 참이면 유지
      (숫자/단답/표 셀 보존), 거짓(헤더·번호·기호 파편)이면 드롭.

    모든 문서가 저정보 파편이라 ``kept`` 가 비는 극단 케이스에서는
    컨텍스트가 완전히 비지 않도록 rerank_score가 가장 높은 1건을 유지한다.
    """
    if not docs:
        return []
    kept = [
        d
        for d in docs
        if len(d.page_content) >= _MIN_CONTEXT_SECTION_LEN
        or _is_informative_short(
            d.page_content,
            str(
                d.metadata.get("section_path")
                or d.metadata.get("current_section")
                or ""
            ),
        )
    ]
    if kept:
        return kept
    # 모든 문서가 저정보 파편인 경우: 최고 점수 1건으로 컨텍스트 공백 방지.
    best = max(docs, key=lambda d: _safe_score(d.metadata.get("rerank_score")))
    logger.warning(
        "[RAG] [RETRIEVE] 전 문서가 저정보 파편 — 최고 점수 1건만 유지 (%d건 중, 대표 %d자)",
        len(docs),
        len(best.page_content) if best else 0,
    )
    return [best]


def _is_reference_chunk(doc: Document) -> bool:
    """참고문헌 목록/부록으로 표시된 청크인지 판정한다."""
    metadata = doc.metadata
    section = str(metadata.get("section_path") or metadata.get("current_section") or "")
    return bool(metadata.get("is_reference")) or is_reference_section(section)


_RE_REFERENCE_QUERY = re.compile(
    r"참고문헌|레퍼런스|bibliograph|references?\b|인용된\s+\S+\s+논문",
    re.IGNORECASE,
)


def _drop_reference_results(
    results: dict[str, list[Document]],
    query: str = "",
) -> tuple[dict[str, list[Document]], int]:
    """본문 후보가 충분할 때만 참고문헌/부록 결과를 검색 풀에서 제거한다.

    부록 전용 질의(예: 하이퍼파라미터 표)를 위해 본문 후보가 부족하면 원본을
    유지한다. 참고문헌을 명시적으로 묻는 질의에서는 제거하지 않는다
    (round-12 pin). 반환값은 ``(결과, 제거된 문서 수)``.
    """
    if query and _RE_REFERENCE_QUERY.search(query):
        return results, 0
    kept = {
        source: [doc for doc in docs if not _is_reference_chunk(doc)]
        for source, docs in results.items()
    }
    # Count DISTINCT body candidates (round-7 interrogate pin): the same
    # chunk surfaced by both BM25 and FAISS must not double-count toward
    # the sufficiency threshold and trigger a wrongful reference drop.
    _distinct_body = {doc_stable_id(doc) for docs in kept.values() for doc in docs}
    if len(_distinct_body) < _MIN_BODY_CANDIDATES:
        return results, 0
    dropped = sum(len(results[source]) - len(docs) for source, docs in kept.items())
    return kept, dropped


def _embed_and_search_faiss_sync(
    faiss_retriever: Any, query_text: str, k: int, query_vector: Any | None = None
) -> tuple[list[Document], float, float] | None:
    """임베딩 추출과 FAISS 인덱스 검색을 단일 동기 작업으로 일괄 수행한다.

    [최적화-03] 기존 경로는 쿼리 임베딩 추출과 FAISS 검색을 각각 별도
    ``asyncio.to_thread`` 로 디스패치해 연속 2회의 스레드 풀 전환(작업 큐잉 +
    Future 래핑 + 이벤트 루프 복귀) 오버헤드가 발생했다. FAISS ``Index.search``
    는 C++ 네이티브 단일 호출(수 ms)로 매우 가벼워 스레드 전환 비용이 검색
    시간을 상회할 수 있으므로, 두 작업을 하나의 동기 단위로 묶어 ``to_thread``
    를 1회만 사용한다.

    순수 CPU/IO 동기 작업만 포함하며 내부에서 이벤트 루프를 재호출하지 않는다.
    ``VectorStoreRetriever`` 가 아니면(테스트 대역 등) ``None`` 을 반환해
    호출자가 기존 비동기 경로(``search_faiss_with_scores``)로 폴백하게 한다.
    ``query_vector`` 가 주어지면 재임베딩을 건너뛰고 FAISS 연산만 계측한다.

    반환: ``(docs, embed_ms, faiss_ms)`` 또는 폴백 신호 ``None``.
    """
    from langchain_core.vectorstores import VectorStoreRetriever

    from core.retriever_factory import (
        _faiss_results_with_scores,
        embed_faiss_query_vector,
    )

    if not isinstance(faiss_retriever, VectorStoreRetriever):
        return None

    embed_ms = 0.0
    if query_vector is None:
        _t_embed = time.perf_counter()
        try:
            query_vector = embed_faiss_query_vector(faiss_retriever, query_text)
        except Exception as e:
            logger.warning(f"[RAG] [RETRIEVE] 쿼리 임베드 실패 — 통합 경로 폴백: {e}")
            return None
        embed_ms = (time.perf_counter() - _t_embed) * 1000.0

    _t_search = time.perf_counter()
    docs = _faiss_results_with_scores(faiss_retriever, query_text, k, query_vector)
    faiss_ms = (time.perf_counter() - _t_search) * 1000.0
    return docs, embed_ms, faiss_ms


async def retrieve_and_rerank(
    state: GraphState, config: RunnableConfig, *, writer: StreamWriter
) -> dict[str, Any]:
    """문서 검색 및 재순위화를 수행합니다."""
    if (
        get_state_attr(state, "is_cached")
        or get_state_attr(state, "intent") == "general"
    ):
        return {}

    t0 = time.perf_counter()
    _retrieve_op = _enter_stage(OperationType.DOCUMENT_RETRIEVAL)
    _retrieve_op.__enter__()

    from core.search_aggregator import AggregationStrategy, SearchResultAggregator

    query = get_state_attr(state, "input")
    search_queries = get_state_attr(state, "search_queries")
    if search_queries:
        query = search_queries[-1]
        logger.debug(
            f"[RAG] [RETRIEVE] 재구성된 쿼리 사용: '{query}' (Retry: {get_state_attr(state, 'retry_count')})"
        )
        SessionManager.add_status_log(
            f"Retrying search with rewritten query: {query}",
            session_id=_get_session_id(config),
        )
    else:
        logger.debug(f"[RAG] [RETRIEVE] 원본 쿼리 기반 검색 시작: '{query}'")

    cfg = config.get("configurable", {})

    if writer is not None:
        await adispatch_custom_event(
            "graph_status",
            {"status": "관련 지식 검색 중..."},
            config=config,
        )
    SessionManager.add_status_log(
        f"지식 베이스 검색 중: {query}", session_id=_get_session_id(config)
    )

    bm25 = cfg.get("bm25_retriever")
    faiss = cfg.get("faiss_retriever")

    from common.config import (
        DYNAMIC_TOP_K_CONFIG,
        ENSEMBLE_WEIGHTS,
        RERANKER_ORDER,
        RETRIEVER_CONFIG,
    )
    from core.retriever_factory import search_bm25_with_scores

    # [수정] R3a-01: 리트리버가 실제 반환한 점수를 메타데이터에서 캡처하도록
    # 점수 주입 검색 헬퍼를 사용한다 (FAISS similarity_search_with_score / BM25 get_top_n+get_scores).
    search_k = int(RETRIEVER_CONFIG.get("search_kwargs", {}).get("k", 25))

    # [TIMING 구간 정의 — 단일 정본]
    # embed_ms: 쿼리 임베딩 라운드트립(Ollama HTTP)만의 시간. FAISS 파이프라인
    #   태스크 내부에서 BM25와 동시 실행되며, pre-embedded 벡터로 FAISS 연산을
    #   분리 계측한다.
    # faiss_ms: FAISS index.search 연산만의 시간(임베딩 제외).
    # bm25_ms: BM25 rank 연산만의 시간.
    # search_ms: gather 전체 wall-time(embed+검색 병렬 구간 포함).
    # aggregate_ms/rerank_ms/merge_ms/total_ms: t0 기준 누적 경과(기존 의미 유지,
    #   로그 파서 호환용). 단계별 순수 소요는 아래 *_ex_ms를 볼 것.
    # rerank_ex_ms: 리랭킹 구간만의 순수 소요(리랭크 시작~종료).
    # merge_ex_ms: 문맥 병합 구간만의 순수 소요(리랭크 종료~머지 종료).
    task_ms: dict[str, float] = {}
    # FAISS 미구성 시에도 "embed_ms=n/a" 표기 경로가 참조하므로 선초기화한다.
    task_ms["embed"] = 0.0

    async def _timed_search(
        source: str, coro: Awaitable[list[Document]]
    ) -> list[Document]:
        started = time.perf_counter()
        try:
            return await coro
        finally:
            task_ms[source] = (time.perf_counter() - started) * 1000

    async def _search_faiss_pipeline() -> list[Document]:
        """FAISS 쿼리 임베딩(I/O)과 벡터 검색을 단일 태스크로 캡슐화한다.

        기존 구현은 임베딩 라운드트립(Ollama HTTP, 150~400ms)을 ``await``로
        직렬 대기한 뒤에야 BM25(CPU 역색인)를 스케줄해, 네트워크 유휴 시간이
        검색 지연에 그대로 누적됐다. 이 코루틴을 BM25 태스크와 함께
        ``asyncio.create_task``로 동시 스케줄하면 두 경로가 겹쳐 실행된다.

        ``_timed_search``의 외부 wall-time 계측과 별개로 embed_ms/faiss_ms를
        각 구간에서 개별 기록해 벤치마크 로거의 시간 분리 계약을 보존한다.

        임베드 실패(테스트 대역 MagicMock 등) 시 pre-embedded 벡터 없이 기존
        경로로 폴백한다.

        [최적화-01] preprocess가 state에 실어 보낸 선계산 벡터가 있으면
        재임베딩(Ollama HTTP)을 건너뛰고 그대로 사용한다.

        [최적화-03] 임베딩 추출 + FAISS ``index.search`` 를 단일 동기 작업으로
        묶어 ``asyncio.to_thread`` 를 1회만 디스패치한다(기존 2회 → 1회). 실제
        ``VectorStoreRetriever`` 가 아니면 ``_embed_and_search_faiss_sync`` 가
        ``None`` 을 반환하므로 아래 비동기 폴백으로 분기한다.
        """
        from core.retriever_factory import search_faiss_with_scores

        q_vec: Any | None = precomputed_q_vec
        if q_vec is not None:
            logger.debug(
                "[RAG] [RETRIEVE] preprocess 선계산 쿼리 벡터 재사용 — 재임베딩 생략"
            )

        fast = await asyncio.to_thread(
            _embed_and_search_faiss_sync, faiss, query, search_k, q_vec
        )
        if fast is not None:
            docs, emb_ms, faiss_calc_ms = fast
            task_ms["embed"] = emb_ms
            task_ms["faiss"] = faiss_calc_ms
            return docs

        # 비동기 폴백: VectorStoreRetriever가 아닌 대역/미구성 경로.
        if q_vec is None:
            try:
                from core.retriever_factory import embed_faiss_query_vector

                _t_embed = time.perf_counter()
                q_vec = await asyncio.to_thread(embed_faiss_query_vector, faiss, query)
                task_ms["embed"] = (
                    (time.perf_counter() - _t_embed) * 1000
                    if q_vec is not None
                    else 0.0
                )
            except Exception as e:
                logger.warning(
                    f"[RAG] [RETRIEVE] 쿼리 임베드 실패 — 통합 경로 폴백: {e}"
                )
                q_vec = None
                task_ms["embed"] = 0.0

        _t_faiss = time.perf_counter()
        try:
            if q_vec is not None:
                return await search_faiss_with_scores(faiss, query, search_k, q_vec)
            return await search_faiss_with_scores(faiss, query, search_k)
        finally:
            # faiss_ms는 순수 FAISS 연산 구간만 기록한다 (embed 제외).
            task_ms["faiss"] = (time.perf_counter() - _t_faiss) * 1000

    # [최적화-01] preprocess가 계산한 쿼리 벡터 재사용. 재작성 쿼리(search_queries)로
    # 검색하는 재시도 라운드에는 원본 벡터가 부적합하므로 첫 검색에만 적용한다.
    precomputed_q_vec: Any | None = None
    if faiss is not None and not search_queries:
        _state_vec = get_state_attr(state, "query_embedding")
        if _state_vec:
            import numpy as np

            precomputed_q_vec = np.asarray(_state_vec, dtype="float32")

    # BM25(CPU 역색인)와 FAISS(임베딩 I/O + index.search)를 즉시 동시 스케줄한다.
    search_tasks = {}
    if bm25:
        search_tasks["bm25"] = asyncio.create_task(
            _timed_search("bm25", search_bm25_with_scores(bm25, query, search_k))
        )
    if faiss:
        search_tasks["faiss"] = asyncio.create_task(_search_faiss_pipeline())

    results = {}
    if search_tasks:
        task_names = list(search_tasks.keys())
        task_results = await asyncio.gather(*search_tasks.values())
        results = dict(zip(task_names, task_results, strict=False))

    search_ms = (time.perf_counter() - t0) * 1000

    results, dropped_refs = _drop_reference_results(results, query)
    if dropped_refs:
        logger.info("[RAG] [RETRIEVE] 참고문헌/부록 청크 %d건 제외", dropped_refs)

    logger.debug(
        f"[RAG] [RETRIEVE] 검색 결과 확보 (BM25: {len(results.get('bm25', []))}, Vector: {len(results.get('faiss', []))})"
    )

    # [수정] R3a-01: 소스별 dict {"bm25": [...], "faiss": [...]}를 그대로 전달해
    # SearchResultAggregator._rrf_fusion_2node가 가중치와 소스별 순위를 실제 적용.
    # score=0.5 하드코딩 폴백 제거 — 리트리버 점수를 명시 캡처하고, 점수가 없는
    # 경우(테스트 대역 등)에만 순위 보존 폴백(0.0)을 사용한다.
    source_results: dict[str, list[AggregatedSearchResult]] = {}
    doc_map: dict[str, Document] = {}
    for source, res in results.items():
        node_results = []
        for doc in res:
            doc_id = doc_stable_id(doc)
            raw_score = doc.metadata.get("score")
            if raw_score is None:
                logger.debug(
                    f"[RAG] [RETRIEVE] {source} 소스 문서에 score 메타데이터 없음 — 순위 보존 폴백"
                )
                raw_score = 0.0
            node_results.append(
                AggregatedSearchResult(
                    doc_id=doc_id,
                    content=doc.page_content,
                    score=_safe_score(raw_score),
                    node_id=source,
                    metadata=doc.metadata,
                )
            )
            if doc_id not in doc_map:
                doc_map[doc_id] = doc
        if node_results:
            source_results[source] = node_results

    aggregator = SearchResultAggregator()
    weights = get_state_attr(state, "search_weights") or {
        "bm25": ENSEMBLE_WEIGHTS[0],
        "faiss": ENSEMBLE_WEIGHTS[1],
    }

    # 실제 집계에 적용되는 가중치만 로그로 기록 (단일 소스 상황 포함)
    applied_desc = ", ".join(
        f"{nid}({weights.get(nid, 1.0):.2f})" for nid in source_results
    )
    logger.debug(f"[RAG] [RETRIEVE] 하이브리드 가중치 적용: {applied_desc}")

    aggregated, _ = aggregator.aggregate_results(
        source_results,
        strategy=AggregationStrategy.WEIGHTED_RRF,
        top_k=search_k,
        weights=weights,
    )

    # [수정] R3a-04: 동적 Top-K 임계값을 RRF 점수 스케일(1/(k+rank))로 보정.
    # MEASURED (2026-10-11, 실코드 WEIGHTED_RRF n=500, p50 0.0016): 0.0015가
    # trigger 약 56%로 pool 12/18을 분리한다. 0.003은 trigger 0%로 dead.
    dynamic_cfg = DYNAMIC_TOP_K_CONFIG
    gap_threshold = float(dynamic_cfg.get("gap_threshold", 0.0015))
    min_candidates = int(dynamic_cfg.get("min_candidates", 12))
    max_candidates = int(dynamic_cfg.get("max_candidates", 18))

    if len(aggregated) >= 10:
        # len>=10 guard: the top1-top10 RRF gap needs 10 scored rows to
        # measure; shorter pools skip the selector and keep min_candidates.
        top_1_score = aggregated[0].aggregated_score
        top_10_score = aggregated[9].aggregated_score
        score_gap = top_1_score - top_10_score

        # 상위 그룹이 명확하면 후보군을 축소하고, 그렇지 않으면 최대 후보를 유지
        dynamic_top_k = min_candidates if score_gap > gap_threshold else max_candidates
        logger.debug(
            f"[RAG] [RETRIEVE] Dynamic Top-K 적용: {dynamic_top_k} "
            f"(Score Gap: {score_gap:.4f} / 임계값: {gap_threshold:.4f})"
        )
    else:
        dynamic_top_k = min_candidates

    # [R3b-02] RRF 집계 점수를 doc_id 기준으로 보관 — min_rerank_chars 미만 쿼리 리랭킹 생략 경로에서
    # rerank_score로 기록해 grade short-circuit이 0.0으로만 평가되는 것을 방지한다.
    rrf_scores: dict[str, float] = {}
    final_docs = []
    for r in aggregated[:dynamic_top_k]:
        doc = doc_map.get(
            r.doc_id,
            Document(page_content=r.content, metadata=r.metadata),
        )
        rrf_scores[r.doc_id] = float(r.aggregated_score)
        final_docs.append(doc)

    aggregate_ms = (time.perf_counter() - t0) * 1000

    if not final_docs:
        q_len = len(query) if query else 0
        logger.warning(f"[RAG] [RETRIEVE] 검색 결과가 없습니다 (Query Length: {q_len})")
        SessionManager.add_status_log(
            "검색 결과가 없습니다.", session_id=_get_session_id(config)
        )
        _bm25_str = f"{task_ms.get('bm25', 0.0):.1f}" if bm25 else "n/a"
        _faiss_str = f"{task_ms.get('faiss', 0.0):.1f}" if faiss else "n/a"
        _embed_str = f"{task_ms.get('embed', 0.0):.1f}" if faiss else "n/a"
        logger.info(
            f"[RAG] [RETRIEVE][TIMING] search_ms={search_ms:.1f} "
            f"aggregate_ms={aggregate_ms:.1f} rerank_ms=n/a "
            f"merge_ms=n/a total_ms={aggregate_ms:.1f} "
            f"bm25_ms={_bm25_str} faiss_ms={_faiss_str} embed_ms={_embed_str}"
        )
        _add_stage_ms("retrieve_ms", aggregate_ms)
        _retrieve_op.__exit__(None, None, None)
        return {"relevant_docs": []}

    from core.async_reranker import get_async_reranker

    reranker = await get_async_reranker()
    rerank_top_k = min(int(GRADING_CONFIG.get("top_k", 5)), len(final_docs))
    min_rerank_chars = int(RETRIEVER_CONFIG.get("min_rerank_chars", 6))
    t_rerank_start = time.perf_counter()
    if len(query or "") < min_rerank_chars:
        ranked_docs = final_docs[:rerank_top_k]
        # [R3b-02] min_rerank_chars 미만 쿼리는 리랭킹을 생략하되 rerank_score(RRF 집계 점수)를 기록해
        # grade short-circuit이 0.0으로만 평가되는 것을 방지한다.
        for doc in ranked_docs:
            doc_key = doc_stable_id(doc)
            doc.metadata["rerank_score"] = rrf_scores.get(doc_key, 0.0)
            doc.metadata["rerank_engine"] = "rrf"
    else:
        preserve_rrf_order = RERANKER_ORDER == "rrf"
        ranked_docs, _ = await reranker.rerank(
            final_docs,
            query=query,
            top_k=len(final_docs) if preserve_rrf_order else rerank_top_k,
        )
        if preserve_rrf_order:
            # Score-only rerank: keep the hybrid RRF order for the context while
            # retaining the reranker score for grade threshold gating.
            scored = {doc_stable_id(doc): doc for doc in ranked_docs}
            ranked_docs = [
                scored[doc_stable_id(doc)]
                for doc in final_docs
                if doc_stable_id(doc) in scored
            ][:rerank_top_k]
        from core.async_reranker import get_active_rerank_engine

        _engine = get_active_rerank_engine()
        for doc in ranked_docs:
            doc.metadata.setdefault("rerank_engine", _engine)
    rerank_ms = (time.perf_counter() - t0) * 1000
    rerank_ex_ms = (time.perf_counter() - t_rerank_start) * 1000
    t_rerank_end = time.perf_counter()
    logger.debug(
        f"[RAG] [RETRIEVE] 리랭킹 선별 완료: {len(final_docs)}개 후보 중 {len(ranked_docs)}개 최종 선별"
    )

    context_docs = cast(list[Document], ranked_docs)
    merged_context_docs = await asyncio.to_thread(
        _merge_adjacent_chunks, context_docs, max_tokens=800
    )
    # [T11] 50자 미만 초단문 섹션 드롭 — generate 컨텍스트가 단편 청크로 오염되지
    # 않도록 필터링한다. 백필 없음: 드롭으로 인한 문서 수 감소는 허용
    # (grade_top_n=3, top_k=10 하한 이상 유지).
    filtered_docs = _filter_min_section_len(merged_context_docs)
    dropped = len(merged_context_docs) - len(filtered_docs)
    if dropped > 0:
        logger.warning(
            "[RAG] [CTX] %d개 초단문 섹션 드롭 (< %d자)",
            dropped,
            _MIN_CONTEXT_SECTION_LEN,
        )
        SessionManager.add_status_log(
            f"{dropped}개 초단문 섹션(50자 미만)을 컨텍스트에서 제외했습니다.",
            session_id=_get_session_id(config),
        )
    merged_context_docs = filtered_docs
    logger.debug(
        f"[RAG] [RETRIEVE] 하이브리드 검색 및 문맥 보강 완료: 최종 {len(merged_context_docs)}개 섹션 구성"
    )

    merge_ms = (time.perf_counter() - t0) * 1000
    merge_ex_ms = (time.perf_counter() - t_rerank_end) * 1000
    total_ms = merge_ms
    _bm25_str = f"{task_ms.get('bm25', 0.0):.1f}" if bm25 else "n/a"
    _faiss_str = f"{task_ms.get('faiss', 0.0):.1f}" if faiss else "n/a"
    _embed_str = f"{task_ms.get('embed', 0.0):.1f}" if faiss else "n/a"
    logger.info(
        f"[RAG] [RETRIEVE][TIMING] search_ms={search_ms:.1f} "
        f"aggregate_ms={aggregate_ms:.1f} rerank_ms={rerank_ms:.1f} "
        f"merge_ms={merge_ms:.1f} total_ms={total_ms:.1f} "
        f"rerank_ex_ms={rerank_ex_ms:.1f} merge_ex_ms={merge_ex_ms:.1f} "
        f"bm25_ms={_bm25_str} "
        f"faiss_ms={_faiss_str} embed_ms={_embed_str}"
    )

    _add_stage_ms("retrieve_ms", total_ms)
    _retrieve_op.__exit__(None, None, None)
    return {"relevant_docs": merged_context_docs}


def _safe_int(raw: Any, default: int = 0) -> int:
    if raw is None:
        return default
    try:
        return int(raw)
    except (TypeError, ValueError):
        return default


def _merge_adjacent_chunks(
    docs: list[Document], max_tokens: int = 1200
) -> list[Document]:
    """리랭크 순서를 유지하면서 같은 페이지의 연속된 청크들을 하나로 합칩니다."""
    if len(docs) <= 1:
        return docs

    from common.utils import count_tokens_rough

    merged_entries: list[tuple[Document, int]] = []
    group_map: dict[tuple[Any, Any, Any], list[int]] = {}

    for doc in docs:
        doc_tokens = count_tokens_rough(doc.page_content)
        next_m = doc.metadata
        key = (next_m.get("source"), next_m.get("page"), next_m.get("current_section"))
        next_start, next_end = next_m.get("start_index"), next_m.get("end_index")
        next_idx = _safe_int(next_m.get("chunk_index"))
        next_score = _safe_score(next_m.get("rerank_score"))

        merged = False
        for idx in group_map.get(key, []):
            existing_doc, current_tokens = merged_entries[idx]
            if current_tokens + doc_tokens + 10 > max_tokens:
                continue

            curr_m = existing_doc.metadata
            curr_start, curr_end = curr_m.get("start_index"), curr_m.get("end_index")

            if curr_end is not None and next_start is not None:
                is_consecutive = abs(next_start - curr_end) <= 5 or (
                    curr_start is not None
                    and next_end is not None
                    and abs(curr_start - next_end) <= 5
                )
            else:
                curr_idx = _safe_int(curr_m.get("chunk_index"))
                is_consecutive = abs(next_idx - curr_idx) <= 1

            if is_consecutive:
                curr_idx = _safe_int(curr_m.get("chunk_index"))
                # Rank order may place the later chunk first. The merged
                # context must still read in document order, so an earlier
                # chunk is prepended and the span shrinks to its start.
                next_before = (
                    next_start is not None
                    and curr_start is not None
                    and next_start < curr_start
                ) or (next_start is None and curr_start is None and next_idx < curr_idx)
                if next_before:
                    existing_doc.page_content = (
                        doc.page_content + "\n\n" + existing_doc.page_content
                    )
                    if next_start is not None:
                        existing_doc.metadata["start_index"] = next_start
                    if curr_end is None:
                        existing_doc.metadata["end_index"] = next_end
                    if "chunk_index" in next_m and "chunk_index" in curr_m:
                        existing_doc.metadata["chunk_index"] = min(next_idx, curr_idx)
                else:
                    existing_doc.page_content += "\n\n" + doc.page_content
                    existing_doc.metadata["end_index"] = (
                        next_end if next_end is not None else curr_end
                    )
                    existing_doc.metadata["chunk_index"] = max(next_idx, curr_idx)
                existing_doc.metadata["rerank_score"] = max(
                    _safe_score(curr_m.get("rerank_score")), next_score
                )
                # Union the page span (round-12 pin): keeping only the
                # first chunk's pages made cross-page citations resolve
                # to the first page instead of the span's actual page.
                _pages_union: list[Any] = []
                for _src_pages in (curr_m.get("pages"), next_m.get("pages")):
                    for _p in _src_pages or []:
                        if _p not in _pages_union:
                            _pages_union.append(_p)
                if _pages_union:
                    existing_doc.metadata["pages"] = sorted(
                        _pages_union, key=lambda v: (v is None, v)
                    )

                merged_entries[idx] = (
                    existing_doc,
                    count_tokens_rough(existing_doc.page_content),
                )
                merged = True
                break

        if not merged:
            group_map.setdefault(key, []).append(len(merged_entries))
            merged_entries.append(
                (
                    Document(page_content=doc.page_content, metadata=copy.copy(next_m)),
                    doc_tokens,
                )
            )

    return [entry[0] for entry in merged_entries]
