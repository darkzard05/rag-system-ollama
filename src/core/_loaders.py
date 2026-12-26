"""
LLM 및 임베딩 모델 로더 구현 계층.

model_loader 모듈에서 분리된 개별 모델 로더/보조 구현이다. load_embedding_model
에서 사용하던 페이로드 분할·재시도·배치 크기 해석 보조 요소, load_llm,
get_available_models, 프리웜(_warmup_models) 등이 위치한다. 기존 import 경로
(``core.model_loader.<symbol>``)는 model_loader 모듈의 재수출로 유지된다.

[분리 경계] model_loader(부모) → _loaders(하위) 단방향. _loaders 는 model_loader
를 모듈 레벨에서 import 하지 않는다(_warmup_models 는 런타임 지연 import 로
ModelManager 를 참조한다).
"""

from __future__ import annotations

import asyncio
import itertools
import logging
import os
import re
import socket
import threading
import time
import weakref
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any, Literal, TypeVar
from urllib.parse import urlparse

if TYPE_CHECKING:
    from langchain_core.embeddings import Embeddings
    from langchain_ollama import OllamaEmbeddings

    # Built lazily by module __getattr__ below; declared here so importers
    # (core.model_loader) see the concrete type.
    _NoTruncateOllamaEmbeddings: type[OllamaEmbeddings]

    class _PayloadCappedEmbeddings(Embeddings):
        def __init__(self, delegate: Embeddings) -> None: ...


from common.config import (
    DEFAULT_EMBEDDING_MODEL,
    MSG_ERROR_OLLAMA_NOT_RUNNING,
    OLLAMA_BASE_URL,
    OLLAMA_KEEP_ALIVE,
    OLLAMA_NUM_CTX,
    OLLAMA_NUM_PREDICT,
    OLLAMA_TEMPERATURE,
    OLLAMA_THINKING,
    OLLAMA_TIMEOUT,
    OLLAMA_TOP_P,
    is_test_env,
)
from common.exceptions import LLMInferenceError
from core.model_identity import model_identity
from services.monitoring.performance_monitor import (
    OperationType,
    get_performance_monitor,
)

T = TypeVar("T")

# 프리워밍 결과. "failed"/"skipped"는 앱 래퍼(src/main.py)만 생성하며,
# 코어 _warmup_models는 나머지 중 하나를 반환하거나 예외를 전파한다.
WarmupOutcome = Literal[
    "completed", "yielded", "ollama_down", "contended", "failed", "skipped"
]


def _build_offloop(builder: Callable[[], T]) -> T:
    """무거운 동기 모델 생성자를 안전하게 실행합니다.

    ``load_embedding_model``은 동기 함수이므로, 비동기 경로에서는
    ``ResourceCoordinator.get_or_build``가 이미 ``asyncio.to_thread``로 이
    함수를 워커 스레드에서 실행합니다(이때 실행 중인 루프가 없음). Streamlit
    시작점 등 동기 진입부에서는 인라인으로 실행됩니다. 본 헬퍼는 두 경로 모두
    동일하게 동작하도록 모델 생성부를 한 곳으로 모읍니다.
    """
    return builder()


# Ollama 임베딩 콜드스타트 레이스 대응 재시도 파라미터.
# Ollama Go 서버는 임베딩 백엔드(llama-server)가 아직 스폰 중/재시작 중일 때
# 내부 연결 실패(연결 거부)를 HTTP 400 + 연결 거부 문자열로 반환한다. 이는
# 일시적 상태이므로 멱등한 임베딩 호출에 한해 지수 백오프로 재시도한다.
_EMBED_RETRY_MAX_ATTEMPTS = 3
_EMBED_RETRY_BACKOFF_SECONDS = (1, 3, 9)
_TEST_EMBED_RETRY_BACKOFF_SECONDS = (0.001, 0.002, 0.003)


def _get_embed_retry_backoff() -> tuple[float, ...]:
    """임베딩 재시도 백오프 정책을 반환합니다.

    테스트 환경에서는 1ms 단위로 축소해 재시도 검증이 실제 수 초를 대기하지
    않도록 한다. 프로덕션에서는 기존 (1, 3, 9)초 정책을 그대로 유지한다.
    """
    if is_test_env():
        return _TEST_EMBED_RETRY_BACKOFF_SECONDS
    return _EMBED_RETRY_BACKOFF_SECONDS


# [B11] 비동기 임베딩 1회 모델 왕복(그룹) 타임아웃(초). 사이클 단위가 아닌
# 시도(attempt) 단위로 적용한다. 사이클 단위로 걸면 3회 재시도+백오프(1+3+9s
# 수면)가 한 번의 wait_for에 몰려 60s 같은 타이트한 값은 콜드스타트를 못견디고,
# 느슨한 값은 1회 호출 hang을 사실상 무제한 방치한다. 시도 내부에서 to_thread
# 호출을 개별 상한(120s — Ollama 콜드스타트/백엔드 스폰 허용)하면 매 시도가
# 유계(bounded)가 되어 총 지연 ≤ 3×(120s + 백오프)로 확정된다.
_EMBED_REQUEST_TIMEOUT_SECONDS = 120.0

# [B11/§NB5] 페이로드 크기 기준 상한(문자 수). 개수 기반 배칭으로는 컨텍스트
# 초과를 막을 수 없으므로(truncate=False에서 오버사이즈 입력은 에러 표면화),
# 한 번에 모델로 보내는 텍스트의 총 char 수를 여기로 캡한다. CJK는 대략
# 문자당 1토큰이므로 12_000자 ≈ 8~9k 토큰으로 안전하다. 단일 텍스트가 상한을
# 넘으면 문자열을 쪼개지 않고 단독 그룹으로 보낸다(모델이 판단).
_EMBED_PAYLOAD_CAP_CHARS = 12_000


def _is_embed_transient_failure(exc: BaseException) -> bool:
    """연결 거부형 오류 본문만 재시도 대상으로 한정한다.

    ``asyncio.TimeoutError``는 유형(type)으로도 재시도 대상으로 인정한다 —
    비동기 경로의 wait_for가 1회 호출 hang을 중단시켰을 때(콜드스타트일 수
    있음) 재시도해야 하기 때문이다. 문자열 "timeout"은 판별하지 않는다.
    """
    if isinstance(exc, asyncio.TimeoutError):
        return True
    # Case-insensitive (round-2 interrogate pin): CPython/httpx render the
    # same failure as "[Errno 111] Connection refused" / "[WinError 10061]
    # Connection refused", which the lowercase Go wording never matched.
    text = str(exc).lower()
    return any(
        marker in text
        for marker in ("actively refused", "connection refused", "connectex")
    )


def _split_by_payload_size(
    texts: list[str], max_chars: int = _EMBED_PAYLOAD_CAP_CHARS
) -> list[list[str]]:
    """페이로드 크기 기준 욕심(greedy) 선분할.

    ``sum(len(t)) <= max_chars`` 가 유지되도록 문자 누적으로 그룹을 만들고,
    원본 순서를 보존한다. 단일 텍스트가 상한을 넘으면 문자열을 중간에서
    쪼개지 않고 단독 그룹으로 반환한다(모델 컨텍스트 판단에 위임).
    """
    groups: list[list[str]] = []
    current: list[str] = []
    current_chars = 0
    for text in texts:
        text_chars = len(text)
        if current and current_chars + text_chars > max_chars:
            groups.append(current)
            current = []
            current_chars = 0
        current.append(text)
        current_chars += text_chars
    if current:
        groups.append(current)
    return groups


def _memo_wrap(embedder: Embeddings) -> Embeddings:
    """쿼리 임베딩 메모이제이션 래퍼. env 토글(기본 on), 생성 시 1회 평가.

    FAISS 검색·시맨틱 리랭커·세맨틱 쿼리 캐시 등 모든 소비 경로가 풀을 통해
    동일 래퍼 인스턴스를 받도록 반환 지점에서 래핑한다. off면 순수 위임.
    """
    if os.getenv("MEMOIZE_EMBEDDING_QUERY", "1") != "1":
        return embedder
    from core.embedding_memo import MemoizingEmbedding  # 순환 방지 lazy import

    return MemoizingEmbedding(embedder)


_torch = None


def _get_torch():
    global _torch
    if _torch is None:
        try:
            import torch as _torch_module

            # 서브모듈을 명시적으로 로드해야 테스트의
            # patch("torch.cuda.is_available") 가 일관되게 적용된다
            # (lazy 로딩 시 패치가 누수됨).
            import torch.cuda

            _torch = _torch_module
        except ImportError:
            _torch = None
    return _torch


_psutil = None


def _get_psutil():
    global _psutil
    if _psutil is None:
        try:
            import psutil as _psutil_module

            _psutil = _psutil_module
        except ImportError:
            _psutil = None
    return _psutil


logger = logging.getLogger("core.model_loader")


async def _aembed_retry_loop(
    attempt_fn: Callable[[], Awaitable[list[list[float]]]],
    log_prefix: str,
) -> list[list[float]]:
    """비동기 임베딩 재시도 루프 공용 코어.

    매 시도는 ``attempt_fn``(=wait_for로 감싼 to_thread 단일 모델 호출)이며,
    ``asyncio.TimeoutError``와 ``_is_embed_transient_failure`` 대상 오류만
    재시도한다. 비일시 오류는 즉시 전파, 소진 시 마지막 예외를 재발생한다.
    """
    last_exc: Exception | None = None
    for attempt in range(_EMBED_RETRY_MAX_ATTEMPTS):
        try:
            return await attempt_fn()
        except TimeoutError as exc:
            last_exc = exc
        except Exception as exc:
            last_exc = exc
            if not _is_embed_transient_failure(exc):
                raise
        if attempt + 1 >= _EMBED_RETRY_MAX_ATTEMPTS:
            break
        backoff_seconds = _get_embed_retry_backoff()
        wait = backoff_seconds[min(attempt, len(backoff_seconds) - 1)]
        logger.info(
            "[MODEL] [EMBED] %s, 재시도 %d/%d (대기 %ds)",
            log_prefix,
            attempt + 2,
            _EMBED_RETRY_MAX_ATTEMPTS,
            wait,
        )
        await asyncio.sleep(wait)
    assert last_exc is not None
    raise last_exc


def _build_payload_capped_embeddings_class() -> type[Embeddings]:
    """Build ``_PayloadCappedEmbeddings`` on first use (lazy import).

    ``from langchain_core.embeddings import Embeddings`` triggers the lazy
    ``langchain_core.embeddings.base`` load (~0.6s in-situ, via runnables).
    Deferring it with the class keeps ``core._loaders`` import-light for
    the settings-dialog resolver path.
    """
    from langchain_core.embeddings import Embeddings

    class _PayloadCappedEmbeddings(Embeddings):
        """HF/ONNX 임베딩 — 페이로드 크기 기준 선분할 + 비동기 타임아웃 래퍼.

        ``HuggingFaceEmbeddings``(=SentenceTransformer)의 내부 배칭은 개수 기준
        (``batch_size``)이라 컨텍스트 초과(payload 크기)를 막지 못한다. 호출자
        경계에서 ``_EMBED_PAYLOAD_CAP_CHARS`` 단위로 선분할해 과잉 입력을 차단하고,
        비동기 경로는 그룹별 ``asyncio.wait_for``로 hang을 중단한다.
        동기 경로는 분할만 적용(기존 동기 시맨틱 유지).
        """

        def __init__(self, delegate: Embeddings) -> None:
            self._delegate = delegate

        @property
        def model(self) -> Any:
            """내부 임베더의 모델 식별자를 위임합니다.

            위임이 없으면 ``MemoizingEmbedding.model``도 None이 되어 파이프라인의
            임베더 신원이 ``unknown``으로 붕괴하고, 서로 다른 HF 모델이 하나의
            벡터 캐시 디렉터리를 공유합니다 (MemoizingEmbedding과 동일 계약).
            """
            return model_identity(self._delegate) or None

        @property
        def model_name(self) -> Any:
            """내부 임베더의 모델명을 위임합니다 (``model`` 미보유 임베더 대비)."""
            return model_identity(self._delegate) or None

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return self._embed_groups(_split_by_payload_size(texts))

        def embed_query(self, text: str) -> list[float]:
            return self.embed_documents([text])[0]

        async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
            groups = _split_by_payload_size(texts)
            return await _aembed_retry_loop(
                lambda: self._aembed_groups(groups),
                "HF 임베딩 일시 오류 감지",
            )

        async def aembed_query(self, text: str) -> list[float]:
            return (await self.aembed_documents([text]))[0]

        def _embed_groups(self, groups: list[list[str]]) -> list[list[float]]:
            results: list[list[float]] = []
            for group in groups:
                results.extend(self._delegate.embed_documents(group))
            return results

        async def _aembed_groups(self, groups: list[list[str]]) -> list[list[float]]:
            results: list[list[float]] = []
            for group in groups:
                results.extend(
                    await asyncio.wait_for(
                        asyncio.to_thread(self._delegate.embed_documents, group),
                        timeout=_EMBED_REQUEST_TIMEOUT_SECONDS,
                    )
                )
            return results

    return _PayloadCappedEmbeddings


_UNSUPPORTED_EMBED_OPTIONS = frozenset(
    {"mirostat", "mirostat_eta", "mirostat_tau", "tfs_z"}
)


def _build_no_truncate_ollama_embeddings_class() -> type[OllamaEmbeddings]:
    """Build ``_NoTruncateOllamaEmbeddings`` on first use (lazy import).

    Importing ``langchain_ollama`` at module load costs ~2.9s in a fresh
    interpreter and used to land on the settings-dialog rerun (measured
    ~2.5s click-to-operable on cold start). Deferring the subclass build
    to first attribute access keeps ``core._loaders`` import-light for the
    model-list resolver, while preserving the ``object`` fallback when
    ``langchain_ollama`` is not installed.
    """
    try:
        from langchain_ollama import OllamaEmbeddings
    except ImportError:
        ollama_base: Any = object
    else:
        ollama_base = OllamaEmbeddings

    class _NoTruncateOllamaEmbeddings(ollama_base):
        """Ollama 임베딩 — `/api/embed` truncate=False 명시."""

        truncate: bool = False

        @property
        def _default_params(self) -> dict[str, Any]:
            """임베딩 요청에 의미 없는 샘플러 옵션과 None 값을 제거한다.

            langchain-ollama 1.x의 ``OllamaEmbeddings._default_params``는
            ``mirostat``/``mirostat_eta``/``mirostat_tau``/``tfs_z``를 값이 None이어도
            그대로 ``options``에 담아 보낸다. Ollama 0.40+는 이를 지원하지 않아
            매 임베딩 요청마다 ``invalid option provided`` 경고를 출력한다.
            """
            params = dict(super()._default_params)
            return {
                key: value
                for key, value in params.items()
                if value is not None and key not in _UNSUPPORTED_EMBED_OPTIONS
            }

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return self._embed_with_retry(texts)

        async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
            return await self._aembed_with_retry(texts)

        async def aembed_query(self, text: str) -> list[float]:
            return (await self._aembed_with_retry([text]))[0]

        @staticmethod
        def _is_context_length_error(err: Any) -> bool:
            if getattr(err, "status_code", None) != 400:
                return False
            return "context length" in str(err).lower()

        def _embed_one_group(self, client: Any, group: list[str]) -> list[list[float]]:
            try:
                resp = client.embed(
                    self.model,
                    group,
                    truncate=self.truncate,
                    options=self._default_params,
                    keep_alive=self.keep_alive,
                )
                return list(resp["embeddings"])
            except Exception as err:
                import ollama

                if isinstance(err, ollama.ResponseError):
                    if self.truncate or not self._is_context_length_error(err):
                        raise
                    logger.warning(
                        "[MODEL] [EMBED] 컨텍스트 초과로 truncate=True 폴백 적용"
                    )
                    resp = client.embed(
                        self.model,
                        group,
                        truncate=True,
                        options=self._default_params,
                        keep_alive=self.keep_alive,
                    )
                    return list(resp["embeddings"])
                raise

        def _embed_group_with_retry(
            self, client: Any, group: list[str]
        ) -> list[list[float]]:
            """Payload group 1개에 대해서만 재시도한다.

            이전 구현은 그룹 중 하나가 일시적 연결 거부로 실패하면 성공한
            그룹까지 포함한 전체 배치를 다시 임베딩했다. 그룹 단위로 재시도
            경계를 두면 실패한 그룹만 다시 보내면 되고, 성공한 그룹의 결과와
            순서는 그대로 보존된다.
            """
            last_exc: Exception | None = None
            for attempt in range(_EMBED_RETRY_MAX_ATTEMPTS):
                try:
                    return self._embed_one_group(client, group)
                except Exception as exc:
                    last_exc = exc
                    if not _is_embed_transient_failure(exc):
                        raise
                    if attempt + 1 >= _EMBED_RETRY_MAX_ATTEMPTS:
                        break
                    backoff_seconds = _get_embed_retry_backoff()
                    wait = backoff_seconds[min(attempt, len(backoff_seconds) - 1)]
                    import core.model_loader

                    core.model_loader.logger.info(
                        "[MODEL] [EMBED] 임베딩 콜드스타트 감지, 재시도 %d/%d (대기 %ds)",
                        attempt + 2,
                        _EMBED_RETRY_MAX_ATTEMPTS,
                        wait,
                    )
                    time.sleep(wait)
            assert last_exc is not None
            raise last_exc

        def _embed_with_retry(self, texts: list[str]) -> list[list[float]]:
            if not getattr(self, "_client", None):
                raise ValueError("Ollama client is not initialized.")
            import concurrent.futures

            client = self._client
            groups = _split_by_payload_size(texts)
            if len(groups) <= 1:
                results: list[list[float]] = []
                for group in groups:
                    results.extend(self._embed_group_with_retry(client, group))
                return results

            ordered: list[list[float]] = []
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=min(4, len(groups))
            ) as executor:
                for embeddings in executor.map(
                    lambda g: self._embed_group_with_retry(client, g), groups
                ):
                    ordered.extend(embeddings)
            return ordered

        async def _aembed_group_with_retry(
            self,
            client: Any,
            group: list[str],
            semaphore: asyncio.Semaphore,
        ) -> list[list[float]]:
            async def _attempt() -> list[list[float]]:
                async with semaphore:
                    return await asyncio.wait_for(
                        asyncio.to_thread(self._embed_one_group, client, group),
                        timeout=_EMBED_REQUEST_TIMEOUT_SECONDS,
                    )

            return await _aembed_retry_loop(_attempt, "임베딩 콜드스타트 감지")

        async def _aembed_with_retry(self, texts: list[str]) -> list[list[float]]:
            if not getattr(self, "_client", None):
                raise ValueError("Ollama client is not initialized.")
            client = self._client
            groups = _split_by_payload_size(texts)
            if not groups:
                return []
            semaphore = asyncio.Semaphore(4)
            tasks = [
                asyncio.create_task(
                    self._aembed_group_with_retry(client, group, semaphore)
                )
                for group in groups
            ]
            try:
                group_results = await asyncio.gather(*tasks)
            except BaseException:
                for task in tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                raise
            ordered: list[list[float]] = []
            for embeddings in group_results:
                ordered.extend(embeddings)
            return ordered

    return _NoTruncateOllamaEmbeddings


def __getattr__(name: str) -> Any:
    """Serve the lazy embedding classes on first access (PEP 562)."""
    builders = {
        "_NoTruncateOllamaEmbeddings": _build_no_truncate_ollama_embeddings_class,
        "_PayloadCappedEmbeddings": _build_payload_capped_embeddings_class,
    }
    builder = builders.get(name)
    if builder is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    cls = builder()
    globals()[name] = cls
    return cls


def _quick_probe_port(url_str: str, timeout_seconds: float = 0.05) -> bool:
    """초고속 소켓 연결 검사로 Ollama 데몬 포트 개방 여부 확인."""
    try:
        parsed = urlparse(url_str)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if parsed.scheme == "https" else 11434)
        with socket.create_connection((host, port), timeout=timeout_seconds):
            return True
    except (OSError, TimeoutError):
        return False


def _is_ollama_server_up() -> bool:
    """캐시 상태 또는 고속 소켓 검사를 통해 Ollama 가용성을 판정 (Fail-Closed)."""
    global _models_cache
    if _models_cache is not None:
        models = _models_cache[1]
        return bool(models) and (MSG_ERROR_OLLAMA_NOT_RUNNING not in models)
    return _quick_probe_port(OLLAMA_BASE_URL, timeout_seconds=0.05)


def generation_options(
    *,
    num_predict: int,
    temperature: float | None = None,
    top_p: float | None = None,
    think: bool | None = None,
) -> dict[str, Any]:
    """ChatOllama ``options`` dict — 모든 추론 바인드의 단일 조립 지점.

    ``ChatOllama._chat_params``는 ``options``가 주어지면 인스턴스 필드를 병합하지
    않고 그 dict만 사용한다. 따라서 ``num_ctx``를 빠뜨린 바인딩은 Ollama가 기본
    컨텍스트(4096)로 모델을 재로드하게 만들어 프리웜된 ``OLLAMA_NUM_CTX`` 러너를
    폐기한다 — 같은 실수가 세 번 발생했다(워밍업 ``54db889``, grade ``edced0c``,
    query-condensation ``40d418a``), 매번 query당 수 초의 재로드 지연을 지불했다.
    이 함수는 ``num_ctx``를 항상 주입하며 ``num_ctx``를 덮어쓸 parameter는 없다.

    호출 사이트는 options dict를 손으로 조립하면 안 된다 —
    :func:`bind_inference` 를 사용한다
    (게이트: ``tests/unit/test_llm_options_gate.py``).
    """
    options: dict[str, Any] = {
        "num_ctx": OLLAMA_NUM_CTX,
        "num_predict": int(num_predict),
    }
    if temperature is not None:
        # float(): settings modal이 runtime temperature를 오버라이드해도 와이어
        # 페이로드가 plain number로 직렬화되도록 한다.
        options["temperature"] = float(temperature)
    if top_p is not None:
        options["top_p"] = float(top_p)
    if think is not None:
        options["think"] = think
    return options


def bind_inference(
    llm: Any,
    *,
    num_predict: int | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
    think: bool | None = None,
    **bind_kwargs: Any,
) -> Any:
    """LLM에 ``options``를 붙여 바인딩하는 유일하게 지원되는 방법.

    ``format``/``reasoning``/``response_format`` 등 추가 바인드 필드는 그대로
    전달된다. ``num_predict``가 None이면 ``options``를 붙이지 않는다 — 이 경우
    ChatOllama는 생성 시점 인스턴스 필드(``num_ctx`` 포함)를 사용하므로 options
    생략은 항상 안전하고, 손으로 쓴 dict만 모델 재로드를 유발한다.
    """
    if not hasattr(llm, "bind"):
        return llm
    if num_predict is None:
        return llm.bind(**bind_kwargs)
    return llm.bind(
        options=generation_options(
            num_predict=num_predict,
            temperature=temperature,
            top_p=top_p,
            think=think,
        ),
        **bind_kwargs,
    )


def bind_warmup_llm(llm: Any, *, num_predict: int = 1) -> Any:
    """실제 생성 경로와 동일한 ``num_ctx``로 워밍업 추론을 바인딩한다.

    ``num_ctx`` 주입과 재로드 회귀 배경은 :func:`generation_options` 문서 참고.

    ``think``는 Ollama 샘플러 option이 아니라 최상위 요청 필드이므로 여기에
    넣지 않는다(넣으면 ``invalid option provided`` 경고만 발생한다).
    """
    return bind_inference(
        llm, num_predict=num_predict, temperature=0.0, top_p=OLLAMA_TOP_P
    )


# 이미 실질 스코어링 워밍을 마친 FlashRank 랭커 객체들. 같은 랭커를 빌드
# 워밍·프리로드·시작 프리웜이 중복으로 스코어링하지 않게 한다. 풀에서 랭커가
# 퇴출된 뒤 새로 생성되면 새 객체이므로 다시 워밍된다.
_flashrank_warmed: weakref.WeakSet[Any] = weakref.WeakSet()


def _flashrank_already_warmed(ranker: Any) -> bool:
    try:
        return ranker in _flashrank_warmed
    except TypeError:
        return False


def _mark_flashrank_warmed(ranker: Any) -> None:
    try:
        _flashrank_warmed.add(ranker)
    except TypeError:
        logger.debug("[WARMUP] FlashRank 랭커가 hash 불가라 워밍 캐시 생략")


async def warmup_flashranker(ranker: Any) -> None:
    """FlashRank ONNX 세션을 실제 스코어링 1회로 확정한다.

    ``get_flashranker()``는 파이썬 래퍼 객체만 반환하며, ONNX InferenceSession과
    가중치는 첫 ``CrossEncoder.rerank``(= predict) 호출에서 로드된다. 따라서
    acquire만으로는 첫 쿼리가 리랭킹 콜드 스타트를 그대로 지불한다(측정 4.7s).

    FlashRank는 빈 passages를 받으면 즉시 반환하므로 1건 이상을 반드시 넘긴다.
    쿼리 경로(AsyncCrossEncoderReranker), 시작 프리웜(:func:`_warmup_models`),
    빌드 프리웜(pipeline_builder)이 이 함수를 공유한다 — 스코어링 워밍의 단일
    owner. 같은 랭커 객체는 한 번만 스코어링한다.
    """
    if _flashrank_already_warmed(ranker):
        logger.debug("[WARMUP] FlashRank 이미 워밍됨 — 중복 스코어링 생략")
        return
    from flashrank import RerankRequest

    request = RerankRequest(query="warmup", passages=[{"id": 0, "text": "warmup"}])
    await asyncio.to_thread(ranker.rerank, request)
    _mark_flashrank_warmed(ranker)


async def _warmup_models() -> WarmupOutcome:
    """시스템 추론 세마포어를 보호하며 자원 누수 없이 실행되는 안정적 프리워밍.

    결과를 ``WarmupOutcome``으로 반환한다: "completed"(성공), "yielded"(사용자
    작업 양보), "ollama_down"(서버 미연결), "contended"(추론 슬롯 대기 초과로
    LLM 단계 양보). 호출부(앱 래퍼/재시도 오케스트레이터)는 이 결과로 재시도를
    결정한다. 예상 외 실패는 기존대로 예외를 전파한다.
    """
    from common.config import DEFAULT_OLLAMA_MODEL
    from core.model_loader import ModelManager
    from core.resource_manager import get_resource_manager
    from core.session import SessionManager

    if not _is_ollama_server_up():
        logger.debug("[WARMUP] Ollama 미연결 상태 — 프리워밍 건너뜀")
        return "ollama_down"

    coordinator = get_resource_manager()

    if SessionManager.any_session_flag("is_generating_answer", "is_building_rag"):
        logger.info("[WARMUP] 사용자 작업 우선 — 임베더 워밍업 양보")
        return "yielded"

    # 1. 임베더 웜업
    try:
        async with coordinator.use_embedder(model_name=DEFAULT_EMBEDDING_MODEL):
            embedder = await ModelManager.get_embedder(None)
            if hasattr(embedder, "aembed_query"):
                await embedder.aembed_query("warmup")
            else:
                await asyncio.to_thread(embedder.embed_query, "warmup")
    except Exception as e:
        logger.debug(f"[WARMUP] 임베더 프리웜 실패 (무시): {e}")

    if SessionManager.any_session_flag("is_generating_answer", "is_building_rag"):
        logger.info("[WARMUP] 사용자 작업 우선 — FlashRank/LLM 워밍업 양보")
        return "yielded"

    # 1.5 FlashRank 웜업 — ONNX InferenceSession을 실질 스코어링 1회로 확정.
    #     래퍼 획득만으로는 첫 쿼리가 리랭킹 콜드 스타트(측정 rerank_ex_ms
    #     3.2~4.8s)를 지불한다. 빌드 후 프리로드는 사용자 작업 중 이 단계를
    #     양보하므로, 빌드→즉시 쿼리 흐름의 첫 쿼리가 콜드 비용을 직접 지불한다.
    #     실패는 격리해 LLM 웜업을 막지 않는다(프리로드 경로와 동일 정책).
    try:
        ranker = await ModelManager.get_flashranker()
        async with coordinator.use_flashranker(ranker=ranker):
            await warmup_flashranker(ranker)
        logger.info("[WARMUP] FlashRank 프리웜 완료")
    except Exception as e:
        logger.warning(
            f"[WARMUP] FlashRank 프리웜 실패 ({type(e).__name__}: {e}) — "
            "LLM 웜업 계속 진행",
            exc_info=True,
        )

    # 2. LLM 웜업 (단일 1-토큰 invoke로 안전 완결)
    try:
        async with (
            coordinator.inference_session(timeout=2.0),
            coordinator.use_llm(model_name=DEFAULT_OLLAMA_MODEL),
        ):
            llm = await ModelManager.get_llm(DEFAULT_OLLAMA_MODEL)
            warm_llm = bind_warmup_llm(llm)
            await warm_llm.ainvoke("warmup")
        logger.info("[WARMUP] LLM+임베더 프리웜 정상 완료")
        return "completed"
    except LLMInferenceError as e:
        # acquire_inference_lock 타임아웃은 LLMInferenceError이지 TimeoutError가
        # 아니다 — 기존 `except TimeoutError` 분기는 죽은 코드였다. 단일 추론
        # 슬롯을 사용자 작업이 잡고 있던 경우는 실패가 아닌 양보로 분류한다.
        if e.details.get("operation") == "acquire_inference_lock":
            logger.debug(f"[WARMUP] LLM 프리웜 건너뜀 (추론 슬롯 대기 시간 초과): {e}")
            return "contended"
        raise
    except Exception as e:
        logger.debug(f"[WARMUP] LLM 프리웜 실패: {e}")
        raise


_endpoint_logged = False


def _log_ollama_endpoint_once() -> None:
    """실제 적용 중인 Ollama 엔드포인트를 프로세스당 1회 기록한다.

    ``OLLAMA_BASE_URL`` 이 잘못된 포트로 오버라이드되면(예: 과거 127.0.0.1:3837)
    모든 임베딩/LLM 호출이 connection refused 로 실패한다. 기동 시 실제 값을
    남겨 설정 불일치를 즉시 식별할 수 있게 한다.
    """
    global _endpoint_logged
    if _endpoint_logged:
        return
    _endpoint_logged = True
    logger.info("[OLLAMA] 적용 엔드포인트: %s", OLLAMA_BASE_URL)
    if not _quick_probe_port(OLLAMA_BASE_URL, timeout_seconds=0.5):
        logger.warning(
            "[OLLAMA] 엔드포인트 연결 실패: %s — OLLAMA_BASE_URL 환경변수/설정을 "
            "확인하십시오 (데몬 미기동 또는 포트 불일치 가능).",
            OLLAMA_BASE_URL,
        )


def _fetch_available_models() -> list[str]:
    """Ollama 모델 목록을 실제로 조회합니다. (캐시 없음)"""
    _log_ollama_endpoint_once()
    try:
        import ollama

        client = ollama.Client(host=OLLAMA_BASE_URL, timeout=5)
        ollama_response = client.list()
        models = []
        if hasattr(ollama_response, "models"):
            for model in ollama_response.models:
                name = model_identity(model) or (
                    model.get("model") if isinstance(model, dict) else None
                )
                if name:
                    models.append(name)
        elif isinstance(ollama_response, dict) and "models" in ollama_response:
            for model in ollama_response["models"]:
                name = model.get("model") or model.get("name")
                if name:
                    models.append(name)
        models.sort()
        return models
    except Exception as e:
        logger.warning(
            "[OLLAMA] 모델 목록 조회 실패 (endpoint=%s): %s — OLLAMA_BASE_URL "
            "환경변수/설정을 확인하십시오.",
            OLLAMA_BASE_URL,
            e,
        )
        return []


# 프로세스 전역 TTL 캐시. UI(Streamlit)뿐 아니라 API 등 비-Streamlit 호출자도
# Ollama ``list()`` HTTP 호출(최대 5s)을 반복하지 않도록 한다. 빈 결과(조회
# 실패)는 짧은 TTL로만 캐시해, Ollama가 늦게 기동해도 빠르게 복구되면서
# 동시에 매 호출마다 5s 타임아웃을 물지 않도록 한다.
_MODELS_CACHE_TTL_SECONDS = 300.0
_MODELS_FAILURE_TTL_SECONDS = 15.0
_models_cache: tuple[float, list[str]] | None = None
_models_cache_generation = 0
_models_cache_lock = threading.Lock()
_models_fetch_schedule_lock = threading.Lock()
_models_fetching_event = threading.Event()


def _models_cache_ttl(models: list[str]) -> float:
    return _MODELS_CACHE_TTL_SECONDS if models else _MODELS_FAILURE_TTL_SECONDS


def _bg_fetch_models_task() -> None:
    """백그라운드에서 모델 목록을 조회해 전역 TTL 캐시를 채웁니다."""
    global _models_cache

    generation = _models_cache_generation
    try:
        models = _fetch_available_models()
        # Store only if no clear landed mid-fetch (round-6 interrogate
        # pin): a pre-clear completion must not resurrect the cleared
        # cache — the next read refetches instead.
        with _models_cache_lock:
            if generation == _models_cache_generation:
                _models_cache = (time.monotonic(), models)
    finally:
        _models_fetching_event.clear()


def _schedule_background_models_fetch() -> None:
    """진행 중인 조회가 없을 때만 단일 백그라운드 조회를 예약합니다."""
    with _models_fetch_schedule_lock:
        if _models_fetching_event.is_set():
            return
        _models_fetching_event.set()
        threading.Thread(
            target=_bg_fetch_models_task,
            name="AsyncModelListFetcher",
            daemon=True,
        ).start()


def _ollama_client_is_stubbed() -> bool:
    """테스트가 ``ollama.Client`` 를 mock으로 교체했는지 판별합니다.

    명시적으로 클라이언트를 스텁한 테스트(캐시/TTL 계약 검증)는 테스트 환경
    fast-path를 우회해 실제 코드 경로를 검증해야 한다. mock이 아니면 로컬
    Ollama 데몬 부재 시 5초 소켓 타임아웃을 물지 않도록 fast-path를 탄다.
    """
    try:
        import ollama
    except ImportError:
        return False
    return hasattr(getattr(ollama, "Client", None), "mock_calls")


def _fetch_available_models_cached(
    non_blocking_fallback: bool = False,
) -> list[str]:
    """Ollama 모델 목록을 TTL 캐시로 반환합니다.

    ``non_blocking_fallback=True`` (UI 메인 스레드 경로)에서는 캐시 미스 시
    ``ollama.Client.list()`` 를 직접 호출하지 않고 백그라운드 조회만 예약한 뒤
    이전 캐시(또는 기본 모델)를 즉시 반환합니다. Streamlit 메인 렌더 스레드가
    최대 5s의 동기 소켓 I/O에 블로킹되는 것을 막습니다.

    ``non_blocking_fallback=False`` (CLI/테스트/명시적 새로고침)에서는 기존처럼
    동기 조회로 최신 값을 반환합니다.
    """
    global _models_cache

    # [최적화] 단위 테스트 환경에서 실제 Ollama 데몬이 없을 때 5초 소켓
    # 타임아웃에 블로킹되지 않도록 즉시 기본 모델 목록을 반환한다. 클라이언트를
    # 명시적으로 스텁한 테스트는 실제 경로를 검증할 수 있도록 통과시킨다.
    if is_test_env() and not _ollama_client_is_stubbed():
        from common.config import DEFAULT_OLLAMA_MODEL

        return [DEFAULT_OLLAMA_MODEL]

    cached = _models_cache
    now = time.monotonic()
    if cached is not None and (now - cached[0] < _models_cache_ttl(cached[1])):
        return list(cached[1])

    if non_blocking_fallback:
        _schedule_background_models_fetch()
        if cached is not None:
            return list(cached[1])
        from common.config import DEFAULT_OLLAMA_MODEL

        # fallback 반환 시 방어적으로 복사본 전달 (호출자의 mutate 방지)
        return [DEFAULT_OLLAMA_MODEL]

    with _models_cache_lock:
        # 락 획득 후 더블 체크 (다른 스레드가 먼저 갱신했을 수 있음)
        cached = _models_cache
        now = time.monotonic()
        if cached is not None and (now - cached[0] < _models_cache_ttl(cached[1])):
            return list(cached[1])

        models = _fetch_available_models()
        _models_cache = (time.monotonic(), models)
        return list(models)


def clear_available_models_cache() -> None:
    """모델 목록 캐시를 무효화합니다. (사이드바 "모델 새로고침" 경로)"""
    global _models_cache, _models_cache_generation

    with _models_cache_lock:
        _models_cache = None
        _models_cache_generation += 1


def _keep_alive_seconds() -> int:
    """OLLAMA_KEEP_ALIVE(기본 "10m")를 초 단위 정수로 변환.

    OllamaEmbeddings.keep_alive는 ``int | None`` 타입이므로 문자열을 그대로
    넘기면 pydantic 검증 오류가 발생한다. 파싱 실패 시 600초(10분)로 폴백한다.
    """
    raw = OLLAMA_KEEP_ALIVE.strip()
    # Ollama durations: 30s / 10m / 1h30m composites (round-13 pin).
    parts = re.findall(r"(\d+)(h|m|s)", raw)
    if parts and "".join(n + u for n, u in parts) == raw:
        multipliers = {"h": 3600, "m": 60, "s": 1}
        return sum(int(n) * multipliers[u] for n, u in parts)
    if re.fullmatch(r"\d+", raw):
        return int(raw)
    return 600


def get_available_models(non_blocking_fallback: bool = False) -> list[str]:
    models = _fetch_available_models_cached(non_blocking_fallback=non_blocking_fallback)
    from common.config import DEFAULT_OLLAMA_MODEL

    return models or [DEFAULT_OLLAMA_MODEL, MSG_ERROR_OLLAMA_NOT_RUNNING]


def resolve_available_models_for_ui() -> tuple[list[str], bool]:
    """UI 다이얼로그용 모델 목록 해석: (표시 목록, Ollama 도달 가능 여부).

    non-blocking 캐시 경로만 사용하므로 캐시 미스 시에도 동기 HTTP 없이
    기본 모델로 즉시 반환한다. 호출 시점의 import 비용(1회성)은 다이얼로그가
    실제로 열리는 래런에서만 지불한다 — 첫 페인트 전에 호출하면 사이드바
    렌더가 모델 스택 import(약 2.6s, langchain_ollama)만큼 늦어진다.

    도달 가능성은 캐시/폴백 모델 목록이 아닌 라이브 포트 점검으로 판정한다.
    TTL 캐시나 캐시 미스 폴백 목록은 데몬이 지금 살아있는지를 말해주지 않는다.
    목록이 남아 있으면 다운 상태에서 reachable=True로 오판해 설정 셀렉터를
    잠그지 못한다(게이트: test_settings_reachability_gate).
    """
    from common.config import DEFAULT_OLLAMA_MODEL

    raw = get_available_models(non_blocking_fallback=True)
    reachable = _quick_probe_port(OLLAMA_BASE_URL, timeout_seconds=0.05)
    models = [m for m in raw if m != MSG_ERROR_OLLAMA_NOT_RUNNING]
    return models or [DEFAULT_OLLAMA_MODEL], reachable


def load_llm(model_name: str) -> Any:
    # [최적화] CI/유닛 테스트 환경에서는 Ollama 서버 없이도 동작하도록 가짜 LLM 반환
    if is_test_env():
        from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
        from langchain_core.messages import AIMessage

        logger.info(f"[TEST] [MOCK] 가짜 LLM 로드됨 (모델명: {model_name})")
        return GenericFakeChatModel(
            messages=itertools.cycle(
                [
                    AIMessage(
                        content='{"final_answer": "안녕하세요! RAG 시스템 테스트 응답입니다. <thinking>테스트 생각 중...</thinking> 질문에 답변해 드릴게요.", "citations": []}'
                    ),
                    AIMessage(
                        content='{"final_answer": "이것은 두 번째 테스트 스트리밍 조각입니다.", "citations": []}'
                    ),
                ]
            )
        )

    with get_performance_monitor().track_operation(
        OperationType.PDF_LOADING, {"model": model_name}
    ):
        from core.custom_ollama import DeepThinkingChatOllama

        return DeepThinkingChatOllama(
            model=model_name,
            # RuntimeSettings resolve at construction: the pydantic-backed
            # ChatOllama fields must hold plain values, not proxies.
            num_predict=OLLAMA_NUM_PREDICT.get(),
            top_p=OLLAMA_TOP_P,
            num_ctx=OLLAMA_NUM_CTX,
            temperature=OLLAMA_TEMPERATURE.get(),
            reasoning=OLLAMA_THINKING.get(),
            base_url=OLLAMA_BASE_URL,
            keep_alive=OLLAMA_KEEP_ALIVE,
            timeout=OLLAMA_TIMEOUT,
        )
