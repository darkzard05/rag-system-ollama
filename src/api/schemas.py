"""
애플리케이션 전체에서 사용되는 데이터 구조(스키마)를 정의합니다.
"""

from typing import Annotated, Any, Literal, TypedDict

from langchain_core.documents import Document
from pydantic import BaseModel, Field, model_validator

from common.utils import coerce_citation_mapping


def reset_or_append(existing: list[str], new: list[str]) -> list[str]:
    """턴 경계 리셋 기반 리스트 리듀서 (search_queries용).

    - `new`가 비어있으면 `[]`를 반환해 턴 시작 시 이전 턴의 재작성 쿼리 잔재를 제거한다.
    - `new`에 값이 있으면 `existing + new`를 반환해 동일 턴 내 재작성 쿼리를 누적한다.
    """
    if not new:
        return []
    return existing + new


def reset_or_add(existing: int, new: int) -> int:
    """턴 경계 리셋 기반 정수 리듀서 (retry_count용).

    - `new == 0`이면 `0`을 반환해 턴 시작 시 이전 턴의 재시도 예산을 리셋한다.
    - `new != 0`이면 `existing + new`를 반환해 동일 턴 내 재시도 횟수를 누적한다.
    """
    if new == 0:
        return 0
    return existing + new


class GraphState(TypedDict):
    """
    RAG 그래프의 상태를 나타냅니다.
    LangGraph의 Reducer 기능을 활용하여 상태 업데이트를 관리합니다.
    """

    input: str
    intent: str | None
    route: Literal["generate", "transform"]  # R1a-06: 라우팅 전용 채널 (intent와 분리)
    search_queries: Annotated[list[str], reset_or_append]
    relevant_docs: list[Document]
    response: str | None
    thought: str | None
    # CTX 재사용 채널: generate이 _apply_ctx_guard 결과 context를 기록하면
    # verify/aquery가 동일 docs 재렌더 없이 재사용한다 (쿼리당 3중 렌더 → 1회).
    # 순수 str이라 체크포인트 직렬화(JsonPlusSerializer) 제약을 만족한다.
    context: str | None
    # [PoC-2] context가 어떤 docs 집합에서 렌더됐는지 지문. verify/aquery가
    # docs 불일치 시 stale 재사용을 거부한다 (순수 str, 직렬화 안전).
    context_fingerprint: str | None
    performance: dict[str, Any] | None
    search_weights: dict[str, float] | None  # 👈 동적 가중치 추가
    # [최적화-01] preprocess가 1회 선계산한 쿼리 벡터(L2 정규화, 순수 list).
    # 캐시 조회와 retrieve가 공유해 쿼리당 Ollama 임베딩 HTTP를 2회→1회로 줄인다.
    # 순수 list[float]라 체크포인트 직렬화 제약을 만족한다.
    query_embedding: list[float] | None
    is_cached: bool
    cached_response: (
        str | None
    )  # preprocess:333 반환 키 (FIX-1: LangGraph 채널 드롭 방지)
    # 캐시 히트 시 원래 답변의 인용을 그대로 재생해 UI 참조를 유지한다.
    cached_citations: list[dict[str, Any]] | None
    # Citations returned by generate. Without this channel LangGraph drops them
    # from the final result, so aquery and the QA trace see no references.
    citations: list[dict[str, Any]] | None
    # Generate returns these alongside response. Without declared channels
    # LangGraph drops them and the QA trace records defaults for every turn.
    confidence: float
    prompt_version: str
    parse_failed: bool
    echo_detected: bool
    over_budget: bool
    regenerated: str
    short_query: bool  # preprocess:337 반환 키 (FIX-1: fast path 채널 드롭 방지)
    retry_count: Annotated[int, reset_or_add]
    verification_route: str | None
    verification_issues: list[str] | None
    regeneration_count: Annotated[int, reset_or_add]


class QueryRequest(BaseModel):
    """질의 요청 스키마"""

    query: str = Field(..., examples=["DeepSeek-R1의 성능은 어때?"])
    session_id: str = Field(default="default", examples=["user-123"])
    model_name: str | None = Field(
        default=None, description="사용할 LLM 모델명 (생략 시 세션 기본값 사용)"
    )


class QueryResponse(BaseModel):
    """질의 응답 스키마"""

    answer: str
    sources: list[dict[str, Any]] = []
    execution_time_ms: float


class LoginRequest(BaseModel):
    """로그인 요청 스키마"""

    username: str
    password: str


class LogoutRequest(BaseModel):
    """로그아웃 요청 스키마 (세션 ID는 선택)"""

    session_id: str | None = None


class TokenResponse(BaseModel):
    """인증 토큰 응답 스키마"""

    access_token: str
    token_type: str = "bearer"
    expires_in: int = 3600
    session_id: str | None = None


class AggregatedSearchResult(BaseModel):
    """통합 검색 결과 스키마 (Graph 내부용)"""

    doc_id: str
    content: str
    score: float
    node_id: str
    metadata: dict[str, Any]


class Citation(BaseModel):
    """답변 내 인용 정보 (경량 LLM 페이로드).

    LLM 은 ``doc_id`` 와 짧은 ``anchor``(핵심 키워드)만 생성한다. 원문 스팬
    (text_span)·섹션(section)·페이지(page)·점수(score)는 검색된 Document 의
    metadata/page_content 에 이미 존재하므로 백엔드가 하이드레이션한다
    (``_generate._enrich_citations``). 이로써 로컬 LLM 이 원문을 토큰 단위로
    재출력(echo)하며 발생하던 꼬리 지연(tail stall)을 제거한다.

    실제 doc_id 는 정수 인덱스가 아니라 fast_hash() 해시 문자열인 경우가 많다
    (graph_builder.py: doc_id = metadata.get("doc_id", fast_hash(page_content))).
    모델이 따옴표 없이 해시를 넣으면 JSON 파싱이 실패하므로, 복구 후 문자열도
    수용하도록 int | str 로 완화한다.
    """

    doc_id: int | str
    anchor: str = ""

    @model_validator(mode="before")
    @classmethod
    def _coerce_llm_shape(cls, data: Any) -> Any:
        """``{"doc:<id>": "<anchor>"}`` 같은 소형 모델 이탈 형태를 정상화한다."""
        return coerce_citation_mapping(data)


class AnswerStructure(BaseModel):
    """구조화된 답변 스키마 (LLM 구조화 출력용)"""

    final_answer: str = Field(description="최종 사용자 답변")
    citations: list[Citation] = Field(
        default_factory=list, description="인용 목록 [doc:N] 참조"
    )
    confidence: float = Field(
        ge=0.0, le=1.0, default=0.8, description="답변 신뢰도 (0.0-1.0)"
    )


# --- 세션 인트로스펙션 (읽기 전용 라우트, api/routes_session.py) ---


class DocumentPoolEntry(BaseModel):
    """세션 문서 풀 항목의 외부 투영.

    pdf_path(서버 파일 경로)는 의도적으로 노출하지 않는다 — 파일 접근은
    /api/v1/pdf/{hash}의 소유권 게이트를 통해야 한다.
    """

    file_hash: str
    file_name: str | None = None
    total_pages: int | None = None
    ready: bool = False
    active: bool = False


class DocumentListResponse(BaseModel):
    """문서 풀 목록 응답."""

    session_id: str
    documents: list[DocumentPoolEntry] = []


class ChatMessageRecord(BaseModel):
    """대화 이력 메시지의 직렬화 안전 스칼라 투영.

    세션 메시지는 Document/metrics 등 런타임 페이로드를 담을 수 있으므로
    표시에 필요한 스칼라 필드만 노출한다.
    """

    msg_id: str
    role: str
    content: str
    msg_type: str = "general"
    timestamp: float | None = None
    error: str | None = None
    cancelled: bool = False


class MessageListResponse(BaseModel):
    """대화 이력 목록 응답."""

    session_id: str
    messages: list[ChatMessageRecord] = []


class BuildProgressResponse(BaseModel):
    """문서 분석 빌드 진행 상태 (BuildState 외부 투영).

    build_token(내부 상관 토큰)은 노출하지 않는다.
    """

    session_id: str
    building: bool
    phase: str
    pct: int
    file_name: str | None = None
    cache_used: bool | None = None
    error: str | None = None
    attempt: int = 0
    started_at: float | None = None
    finished_at: float | None = None


class ModelListResponse(BaseModel):
    """Ollama 모델 목록 응답.

    ollama_reachable은 기본값이 없다: verdict는 live probe에서 와야 하며,
    "모르므로 up"으로 직렬화되는 와이어 기본값은 금지된다
    (GATE: tests/unit/test_settings_reachability_gate.py).
    """

    models: list[str] = []
    ollama_reachable: bool
