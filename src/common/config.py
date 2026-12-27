"""
config.yml 파일과 환경 변수에서 애플리케이션 설정을 로드합니다.
"""

import logging
import os
import secrets
from collections.abc import Callable
from pathlib import Path
from typing import Any, Union

import yaml
from dotenv import load_dotenv

from common.runtime_settings import RuntimeSetting

# CI has no .env file; a developer's local .env must not change results of a
# parity run. DOTENV_DISABLE=1 (set by scripts/maintenance/ci_parity.py) keeps
# local and CI environments identical.
if os.getenv("DOTENV_DISABLE") != "1":
    load_dotenv()
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 테스트 환경 감지 단일 진입점 (Phase 4: IS_CI_TEST/IS_UNIT_TEST 중앙화)
# ---------------------------------------------------------------------------
_TEST_MODE_WARNED: bool = False


def is_test_env() -> bool:
    """테스트 환경 감지 단일 진입점 (Phase 4: IS_CI_TEST/IS_UNIT_TEST 중앙화).

    매 호출 시점의 env를 그대로 읽는다(캐시하지 않음). 테스트가
    monkeypatch.delenv/setenv로 동적으로 플래그를 토글하며 실제 로직을
    검증할 수 있어야 하므로, 런타임 중간에 env가 뒤집혀도 그것을 존중한다.
    프로덕션에서 실수로 env가 설정된 경우 가시적 경고를 남긴다.
    """
    global _TEST_MODE_WARNED
    pytest_active = os.getenv("PYTEST_CURRENT_TEST") is not None
    test_mode = (
        os.getenv("IS_CI_TEST") == "true"
        or os.getenv("IS_UNIT_TEST") == "true"
        # [최적화] pytest 는 실행 중 PYTEST_CURRENT_TEST 를 자동 주입한다.
        or pytest_active
    )
    # PYTEST_CURRENT_TEST 는 pytest 가 실행 중에만 주입하는 표준 신호이므로
    # 경고 노이즈를 만들지 않는다. 명시 플래그(IS_CI_TEST/IS_UNIT_TEST)만 경고.
    if test_mode and not pytest_active and not _TEST_MODE_WARNED:
        _TEST_MODE_WARNED = True
        logger.warning(
            "테스트 환경 플래그 감지 (IS_CI_TEST/IS_UNIT_TEST) "
            "— 프로덕션 실행이면 env를 제거하십시오."
        )
    return test_mode


PROJECT_ROOT = Path(__file__).parent.parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.yml"


def _load_config() -> dict[str, Any]:
    try:
        if not CONFIG_PATH.exists():
            raise FileNotFoundError(f"Config file not found at: {CONFIG_PATH}")
        with open(CONFIG_PATH, encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except Exception as e:
        logger.critical(f"Failed to load configuration: {e}")
        raise RuntimeError(f"설정 파일 로드 실패: {e}") from e


def _get_env(key: str, default: Any, cast_type: Callable[[Any], Any] = str) -> Any:
    value = os.getenv(key)
    if value is None:
        return default
    try:
        return cast_type(value)
    except (ValueError, TypeError):
        return default


def _bounded_positive_int(
    raw: Any,
    *,
    name: str,
    config_key: str,
    maximum: int = 1024,
) -> int:
    """Coerce and bound an integer that crossed the YAML/env boundary.

    ``_get_env`` returns the YAML value unchanged when the env var is absent,
    so a quoted number stays a string. Parsing here keeps raw config data from
    reaching a typed consumer such as onnxruntime's session options. The upper
    bound rejects absurd thread counts: 100000 produces an unbounded ONNX
    thread pool that never finishes building the session.
    """
    if isinstance(raw, bool):
        raise ValueError(
            f"{name} must be an integer >= 1, got {raw!r} (bool). "
            f"Set env {name} or config key {config_key} to an integer >= 1."
        )
    try:
        value = int(raw)
    except (TypeError, ValueError):
        raise ValueError(
            f"{name} must be an integer, got {raw!r} "
            f"(type={type(raw).__name__}). "
            f"Set env {name} or config key {config_key} to an integer >= 1."
        ) from None
    if not 1 <= value <= maximum:
        raise ValueError(
            f"{name} must be an integer in [1, {maximum}], got {value}. "
            f"Set env {name} or config key {config_key} to a bounded value."
        )
    return value


def _resolve_cache_hmac_secret(configured: str | None) -> str:
    """CACHE_HMAC_SECRET 값을 결정합니다.

    명시적으로 설정되지 않은 경우(None/빈 문자열) 암호학적으로 안전한 난수 키를
    생성하고 `.model_cache/.cache_hmac_key`에 영속화해 재시작 후에도 동일하게
    유지되도록 합니다. 영속 키가 없으면 매 재시작마다 기존 캐시 메타데이터 HMAC이
    무효화되므로 반드시 파일로 보존합니다.

    이 키 자동 생성은 pickle 직렬화 제거와 함께 RCE 경로를 차단하는
    defense-in-depth(다층 방어)입니다. HMAC 무결성 검증은 항상 활성화되어
    변조된 `.meta` 파일은 HMAC 불일치로 거부됩니다.
    ⚠️ 키 파일은 비공개로 유지되어야 합니다(.model_cache/ 는 .gitignore 대상).
    """
    if configured and configured.strip():
        return configured
    key_path = PROJECT_ROOT / ".model_cache" / ".cache_hmac_key"
    existing = None
    if key_path.exists():
        try:
            existing = key_path.read_text(encoding="utf-8").strip()
        except OSError:
            existing = None
    if existing:
        return existing
    generated = secrets.token_hex(32)
    try:
        key_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.write(fd, generated.encode("utf-8"))
        finally:
            os.close(fd)
    except OSError:
        # 0o600 플래그 open이 실패하는 환경(일부 Windows)은 폴백으로 기록.
        # 기존 enforce_file_permissions와 동일하게 nt에서는 권한 오류를 무시.
        try:
            key_path.write_text(generated, encoding="utf-8")
        except OSError as e:
            logger.warning(f"HMAC 키 영속화 실패(메모리 전용으로 동작): {e}")
    return generated


_config = _load_config()

# --- 1. 모델 설정 (Models) ---
# Tuned-value invariant: the pinned knobs below (timeout, keep_alive, num_ctx,
# ollama_num_predict, temperature, top_p) carry the same value in all three
# layers — this file's ``_models_config.get()`` fallback, config.yml, and
# .env.example. Env vars override config.yml, and a stale fallback resurrects
# known-bad values when a yml key is missing (120s timeout cut long streams,
# "5m" keep_alive reloaded idle models; 1d8fea4/ef8c2cd). Gate:
# tests/unit/test_config_tuning_gate.py.
_models_config = _config.get("models", {})
DEFAULT_OLLAMA_MODEL: str = os.getenv(
    "DEFAULT_OLLAMA_MODEL",
    _models_config.get("default_ollama", "qwen3:4b-instruct-2507-q4_K_M"),
)
OLLAMA_BASE_URL: str = _get_env(
    "OLLAMA_BASE_URL", _models_config.get("base_url", "http://127.0.0.1:11434")
)
# Generation knobs the settings modal owns at runtime. The startup defaults
# still come from config.yml/env; ``.get()`` resolves the live override.
# num_ctx/top_p stay plain constants: they feed the token-budget math in
# core.graph._generate._resolve_ctx_budgets and are not user-facing knobs.
OLLAMA_NUM_PREDICT: RuntimeSetting = RuntimeSetting(
    "ollama_num_predict",
    _get_env("OLLAMA_NUM_PREDICT", _models_config.get("ollama_num_predict", 2048), int),
)
OLLAMA_TEMPERATURE: RuntimeSetting = RuntimeSetting(
    "ollama_temperature",
    _get_env("OLLAMA_TEMPERATURE", _models_config.get("temperature", 0.1), float),
)
OLLAMA_NUM_CTX: int = _get_env(
    "OLLAMA_NUM_CTX", _models_config.get("num_ctx", 10240), int
)
OLLAMA_TOP_P: float = _get_env("OLLAMA_TOP_P", _models_config.get("top_p", 0.8), float)
OLLAMA_THINKING: RuntimeSetting = RuntimeSetting(
    "ollama_thinking",
    _get_env(
        "OLLAMA_THINKING",
        _models_config.get("thinking", True),
        lambda x: str(x).lower() == "true",
    ),
)
OLLAMA_KEEP_ALIVE: str = _get_env(
    "OLLAMA_KEEP_ALIVE",
    _models_config.get("keep_alive", "30m"),
)
MODEL_CACHE_DIR: str = _get_env(
    "MODEL_CACHE_DIR",
    _models_config.get("cache_dir", ".model_cache"),
)
EMBEDDING_BATCH_SIZE: Union[int, str] = _get_env(
    "EMBEDDING_BATCH_SIZE",
    _models_config.get("embedding_batch_size", 16),
    lambda x: int(x) if str(x).isdigit() else x,
)
EMBEDDING_DEVICE: str = _get_env(
    "EMBEDDING_DEVICE", _models_config.get("embedding_device", "auto")
)
MAX_CACHED_MODELS: int = _get_env(
    "MAX_CACHED_MODELS", _models_config.get("max_cached_models", 5), int
)
# [WAVE4] 동시 추론 수는 int >= 1 여야 한다. 0 이하 또는 비정수면 로드 시점에
# 명확한 에러를 발생시킨다 (런타임 크래시나 1로의 묵시적 강제 변환 금지).
_MAX_CONCURRENT_INFERENCE_RAW: Any = _get_env(
    "MAX_CONCURRENT_INFERENCE",
    _models_config.get("max_concurrent_inference", 1),
    int,
)
if not isinstance(_MAX_CONCURRENT_INFERENCE_RAW, int) or isinstance(
    _MAX_CONCURRENT_INFERENCE_RAW, bool
):
    raise ValueError(
        "MAX_CONCURRENT_INFERENCE must be an integer, "
        f"got {_MAX_CONCURRENT_INFERENCE_RAW!r} "
        f"(type={type(_MAX_CONCURRENT_INFERENCE_RAW).__name__}). "
        "Set env MAX_CONCURRENT_INFERENCE or config key "
        "models.max_concurrent_inference to an integer >= 1."
    )
if _MAX_CONCURRENT_INFERENCE_RAW <= 0:
    raise ValueError(
        "MAX_CONCURRENT_INFERENCE must be an integer >= 1, "
        f"got {_MAX_CONCURRENT_INFERENCE_RAW}. "
        "OOM risk: values < 1 would disable the inference guard. "
        "Set env MAX_CONCURRENT_INFERENCE or config key "
        "models.max_concurrent_inference to an integer >= 1."
    )
MAX_CONCURRENT_INFERENCE: int = _MAX_CONCURRENT_INFERENCE_RAW
# [T2] 동시 추론 부하 검증 게이트 — True + 부하 검증 완료 전까지는
# effective bound가 1로 고정된다 (기본값 False = 직렬 추론 유지).
# config key: models.allow_concurrent_inference, env: ALLOW_CONCURRENT_INFERENCE.
INFERENCE_CONCURRENCY_LOAD_TESTED: bool = _get_env(
    "ALLOW_CONCURRENT_INFERENCE",
    _models_config.get("allow_concurrent_inference", False),
    lambda x: str(x).lower() == "true",
)
MAX_RESOURCE_POOL_SIZE: int = _get_env(
    "MAX_RESOURCE_POOL_SIZE", _models_config.get("max_resource_pool_size", 5), int
)
MAX_RESOURCE_POOL_SIZE_BYTES: int = _get_env(
    "MAX_RESOURCE_POOL_SIZE_BYTES",
    _models_config.get("max_resource_pool_size_bytes", 536870912),
    int,
)
OLLAMA_TIMEOUT: int = _get_env(
    "OLLAMA_TIMEOUT", _models_config.get("timeout", 300), int
)
ENABLE_OLLAMA_PRESSURE_FALLBACK: bool = _get_env(
    "ENABLE_OLLAMA_PRESSURE_FALLBACK",
    _models_config.get("enable_ollama_pressure_fallback", False),
    lambda x: str(x).lower() == "true",
)
HOST_PRESSURE_THRESHOLD: float = _get_env(
    "HOST_PRESSURE_THRESHOLD",
    _models_config.get("host_pressure_threshold", 85.0),
    float,
)

# --- 2. 임베딩 설정 (Embeddings) ---
DEFAULT_EMBEDDING_MODEL: str = _get_env(
    "DEFAULT_EMBEDDING_MODEL",
    "nomic-embed-text-v2-moe",
)
AVAILABLE_EMBEDDING_MODELS: list[str] = [DEFAULT_EMBEDDING_MODEL]

# --- 3. RAG 파이프라인 설정 (RAG) ---
_rag_config = _config.get("rag", {})
VECTOR_STORE_CONFIG: dict = _rag_config.get("vector_store", {})
RETRIEVER_CONFIG: dict = _rag_config.get("retriever", {})
DYNAMIC_WEIGHTING_CONFIG: dict = RETRIEVER_CONFIG.get(
    "dynamic_weighting", {"enabled": False}
)
ENSEMBLE_WEIGHTS: list[float] = RETRIEVER_CONFIG.get("ensemble_weights", [0.4, 0.6])
# P0-1: BM25 backend selector (gradual wrapping). "rank-bm25" default.
RETRIEVER_BM25_BACKEND: str = str(
    _get_env("BM25_BACKEND", RETRIEVER_CONFIG.get("bm25_backend", "rank-bm25"))
).lower()
# R3a-04: RRF 점수 스케일(1/(k+rank)) 기준 동적 top-k 임계값 config (기본 gap 0.003)
DYNAMIC_TOP_K_CONFIG: dict = RETRIEVER_CONFIG.get(
    "dynamic_top_k",
    {"gap_threshold": 0.003, "min_candidates": 12, "max_candidates": 18},
)

_reranker_config = _rag_config.get("reranker", {})
RERANKER_MODEL_NAME: str = _reranker_config.get("model_name", "ms-marco-MultiBERT-L-12")
# RERANKER_ENGINE lets benchmarks and the settings UI pick auto/flashrank/semantic.
# Unknown values fall back to the default so a typo cannot silently disable reranking.
RERANKER_ENGINE: RuntimeSetting = RuntimeSetting(
    "reranker_engine",
    _get_env("RERANKER_ENGINE", _reranker_config.get("engine", "auto"), str).lower(),
    choices=("auto", "flashrank", "semantic"),
)
# Final document order. "score" keeps the reranker's ordering; "rrf" keeps the
# hybrid RRF ordering and uses reranker scores only for grade gating.
RERANKER_ORDER: str = _get_env(
    "RERANKER_ORDER", _reranker_config.get("order", "score"), str
).lower()
# FlashRank cross-encoder max sequence length. 512 is the library default; shorter
# values cut CPU inference time roughly linearly at the cost of truncating long
# chunks. 384 won the golden-set A/B (same context recall, lower rerank latency).
# RERANKER_MAX_LENGTH lets benchmarks sweep it without editing config.yml.
RERANKER_MAX_LENGTH: int = _get_env(
    "RERANKER_MAX_LENGTH", _reranker_config.get("max_length", 384), int
)


# FlashRank ONNX session intra-op threads. The configured value is a
# ceiling: oversubscribing beyond logical cores slows rerank down
# (affinity-pinned measurement: 4 cores -> 12 threads +13% vs 8; 2 cores
# -> 12 threads +8% vs 8), so the effective value clamps to cpu_count.
def _reranker_threads() -> int:
    configured = _bounded_positive_int(
        _get_env(
            "RERANKER_ONNX_INTRA_OP_THREADS",
            _reranker_config.get("onnx_intra_op_threads", 8),
        ),
        name="RERANKER_ONNX_INTRA_OP_THREADS",
        config_key="reranker.onnx_intra_op_threads",
    )
    return max(1, min(configured, os.cpu_count() or configured))


RERANKER_ONNX_INTRA_OP_THREADS: int = _reranker_threads()

TEXT_SPLITTER_CONFIG: dict = _rag_config.get(
    "text_splitter",
    {
        "chunk_size": 500,
        "chunk_overlap": 100,
        "chunk_size_tokens": 512,
        "embedding_token_limit": 448,
    },
)
SEMANTIC_CHUNKER_CONFIG: dict = _rag_config.get("semantic_chunker", {"enabled": False})

# 쿼리 캐시 설정 (선택적 opt-in — 기본값 off)
# Semantic hits (similarity >= threshold) replay a previous answer even when
# the question differs slightly; the speed win only materializes on
# near-duplicate repeat questions, while a wrong replay is a confident wrong
# answer. Default off keeps first-request behavior deterministic; enable the
# "Answer cache" toggle in settings (or query_cache.enabled in config.yml)
# when the repeat-question workload justifies it.
_query_cache_config = _rag_config.get("query_cache", {})
# The settings modal owns this flag at runtime; config.yml no longer carries it.
QUERY_CACHE_ENABLED: RuntimeSetting = RuntimeSetting(
    "query_cache_enabled", bool(_query_cache_config.get("enabled", False))
)
QUERY_CACHE_TTL: int = int(_query_cache_config.get("ttl_seconds", 3600))
QUERY_CACHE_MIN_CONF: float = float(_query_cache_config.get("min_confidence", 0.85))
# 시맨틱 캐시 유사도 임계값 — 기본 0.95는 기존 SemanticCache 기본값과 동일해
# 배선 전후 동작이 같다. config.yml(0.92)이 설정되면 그 값이 적용된다.
QUERY_CACHE_SIMILARITY: float = float(
    _query_cache_config.get("similarity_threshold", 0.95)
)

# 채점(grading) 단계 설정
_grading_config = _rag_config.get("grading", {})
GRADING_ENABLED: RuntimeSetting = RuntimeSetting(
    "grading_enabled", bool(_grading_config.get("enabled", True))
)

# --- 4. 파싱 및 하이드레이션 (Parsing) ---
PARSING_CONFIG: dict = _rag_config.get("parsing", {})
HYDRATION_MODE: str = PARSING_CONFIG.get("hydration_mode", "precision_clip")
# 정상 스트림 종료 후 done 방출 전 하이드레이션 tail 대기 상한(초).
# 이 시간을 넘긴 태스크는 취소하지 않고 백그라운드에서 완료되도록 둔다
# (UI는 좌표 미도착을 논블로킹으로 처리하므로 체감 지연을 만들지 않는다).
HYDRATION_TAIL_DRAIN_TIMEOUT_SECONDS: float = _get_env(
    "HYDRATION_TAIL_DRAIN_TIMEOUT_SECONDS",
    PARSING_CONFIG.get("hydration_tail_drain_timeout_seconds", 0.15),
    float,
)
# 중단(클라이언트 절단·aclose) 시 하이드레이션 태스크 취소 후 대기 상한(초).
# 정상 종료의 30초 상한과 달리, 이미 포기된 턴은 자원을 즉시 반납해야 하므로
# 짧게 잡는다. 태스크는 먼저 cancel()되므로 대개 즉시 회수된다.
HYDRATION_ABORT_DRAIN_TIMEOUT_SECONDS: float = _get_env(
    "HYDRATION_ABORT_DRAIN_TIMEOUT_SECONDS",
    PARSING_CONFIG.get("hydration_abort_drain_timeout_seconds", 1.0),
    float,
)
VECTOR_STORE_CACHE_DIR: str = str(
    PROJECT_ROOT
    / _rag_config.get("vector_store_cache_dir", ".model_cache/vector_store_cache")
)

# --- 5. 프롬프트 설정 (Prompts) ---
# prompts 섹션은 config.yml의 rag.prompts 아래에 있음
_prompts_config = _rag_config.get("prompts") or {}
TOKEN_ESTIMATION_PROXY: str = _prompts_config.get("token_estimation_proxy", "")


def _resolve_analysis_protocol(prompts: dict) -> str:
    """Resolve ANALYSIS_PROTOCOL from the prompts section.

    Missing/null/empty/whitespace-only ``analysis_protocol`` means "no
    dedicated protocol" and falls back to the proxy text; any non-empty
    value is used verbatim. (The removed config.yml copy differed from
    the proxy by one trailing space; the proxy is canonical now.)
    """
    raw = prompts.get("analysis_protocol")
    if isinstance(raw, str) and raw.strip():
        return raw
    return prompts.get("token_estimation_proxy", "") or ""


ANALYSIS_PROTOCOL: str = _resolve_analysis_protocol(_prompts_config)
GRADING_CONFIG: dict = _prompts_config.get("grading", {})
PROMPT_TEMPLATES_CONFIG: dict = _prompts_config.get("prompt_templates", {})
GRADE_PROMPT_CONFIG: dict = _prompts_config.get("grade", {})
VERIFY_PROMPT_CONFIG: dict = _prompts_config.get("verify", {})
GENERATE_PROMPT_CONFIG: dict = _prompts_config.get("generate", {})
GENERATION_VALIDATION_CONFIG: dict = _prompts_config.get("generation_validation", {})
QUERY_CONDENSATION_CONFIG: dict = _prompts_config.get("query_condensation", {})

# --- 6. 보안 및 캐시 (Security & Global Cache) ---
_cache_security_config = _config.get("cache_security", {})
CACHE_SECURITY_LEVEL: str = _get_env(
    "CACHE_SECURITY_LEVEL", _cache_security_config.get("security_level", "medium"), str
)
CACHE_HMAC_SECRET: str | None = _resolve_cache_hmac_secret(
    _get_env("CACHE_HMAC_SECRET", _cache_security_config.get("hmac_secret"), str)
)
CACHE_TRUSTED_PATHS: list[str] = _cache_security_config.get("trusted_paths", [])
CACHE_CHECK_PERMISSIONS: bool = _get_env(
    "CACHE_CHECK_PERMISSIONS",
    _cache_security_config.get("check_permissions", True),
    lambda x: str(x).lower() == "true",
)

_expected_file_mode = _cache_security_config.get("expected_file_mode", 0o644)
CACHE_EXPECTED_FILE_MODE: int = (
    int(_expected_file_mode, 0)
    if isinstance(_expected_file_mode, str)
    else _expected_file_mode
)
_expected_dir_mode = _cache_security_config.get("expected_dir_mode", 0o755)
CACHE_EXPECTED_DIR_MODE: int = (
    int(_expected_dir_mode, 0)
    if isinstance(_expected_dir_mode, str)
    else _expected_dir_mode
)

ENABLE_VECTOR_CACHE: RuntimeSetting = RuntimeSetting(
    "enable_vector_cache",
    _get_env("ENABLE_VECTOR_CACHE", True, lambda x: str(x).lower() == "true"),
)

# --- 6.5 평가 설정 (Evaluation) ---
_evaluation_config = _config.get("evaluation", {})
EVAL_JUDGE_MODEL: str = _get_env(
    "EVAL_JUDGE_MODEL",
    _evaluation_config.get("judge_model", "qwen3:4b-instruct-2507-q4_K_M"),
)

# --- 6.5.1 QA trace (답변 평가용 JSONL 로그) ---
_qa_log_config = _evaluation_config.get("qa_log", {})
QA_LOG_ENABLED: bool = _get_env(
    "QA_LOG_ENABLED",
    _qa_log_config.get("enabled", True),
    lambda x: str(x).lower() in {"1", "true", "yes", "on"},
)
QA_LOG_PATH: str = _get_env(
    "QA_LOG_PATH", _qa_log_config.get("path", "logs/qa_trace.jsonl")
)
QA_LOG_MAX_ANSWER_CHARS: int = int(_qa_log_config.get("max_answer_chars", 0))
QA_LOG_ROTATE_MAX_BYTES: int = int(_qa_log_config.get("rotate_max_bytes", 209715200))
QA_LOG_ROTATE_BACKUPS: int = int(_qa_log_config.get("rotate_backups", 5))

# --- 6.6 CORS 설정 (CORS) ---
_cors_config = _config.get("cors", {})


def _parse_allow_origins(value: Any) -> list[str]:
    """cors.allow_origins boundary 정규화: None→[], str→[str], list→[str]."""
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return [str(item) for item in value if item] if isinstance(value, list) else []


CORS_ALLOW_ORIGINS: list[str] = _parse_allow_origins(
    _cors_config.get("allow_origins", [])
)

# --- 7. UI 메시지 (UI) ---
_ui_config = _config.get("ui", {})

_ui_streaming = _ui_config.get("streaming", {})
UI_STREAMING_TIMEOUT: int = _ui_streaming.get("timeout_seconds", 30)
_ui_setup = _ui_streaming.get("setup_timeout_seconds", 0)
UI_STREAMING_SETUP_TIMEOUT: int = (
    _ui_setup if _ui_setup and _ui_setup > 0 else UI_STREAMING_TIMEOUT
)
UI_STREAMING_HARD_TIMEOUT: int = _ui_streaming.get("hard_timeout_seconds", 0)
UI_STREAM_WORKERS: int = _get_env(
    "UI_STREAM_WORKERS", _ui_streaming.get("max_workers", 3), int
)

_raw_cbs = _ui_streaming.get("content_buffer_size", 4)
if not 1 <= _raw_cbs <= 16:
    logger.warning(
        "[CONFIG] content_buffer_size=%s 가 1..16 범위를 벗어나 16으로 클램프합니다.",
        _raw_cbs,
    )
    _raw_cbs = max(1, min(16, _raw_cbs))
UI_CONTENT_BUFFER_SIZE: int = _raw_cbs
UI_STREAMING_CONTENT_TIMEOUT_MS: float = float(
    _ui_streaming.get("content_timeout_ms", 10.0)
)
UI_STREAMING_THOUGHT_BUFFER_SIZE: int = int(_ui_streaming.get("thought_buffer_size", 5))
UI_STREAMING_THOUGHT_TIMEOUT_MS: float = float(
    _ui_streaming.get("thought_timeout_ms", 100.0)
)

# UX-5: dead chat_guide key removed (MSG_CHAT_GUIDE was loaded but never rendered).
# Dead MSG_PDF_VIEWER_NO_FILE removed after i18n migration (43c5368); use t("viewer_no_pdf").

MSG_ERROR_OLLAMA_NOT_RUNNING: str = _ui_config.get(
    "error_ollama_not_running",
    "Ollama 서버에 연결할 수 없습니다. 서버가 실행 중인지 확인해 주세요.",
)

# --- 9. 검증 설정 (Verification) ---
_verification_config = _config.get("verification", {})
VERIFICATION_ENABLED: bool = _verification_config.get("enabled", False)
VERIFICATION_SAMPLE_RATE: float = _verification_config.get("sample_rate", 0.1)
