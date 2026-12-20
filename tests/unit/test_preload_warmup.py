"""
P2 검증: _preload_model의 LLM·FlashRank 실질 워밍 추론.

프리로드 step3(get_llm)가 단순 클라이언트 생성에 그치면 첫 쿼리가 Ollama 콜드
모델 로드(~20s)를 지불하므로, 실질 워밍 추론(invoke("warmup"))이 정확히 1회
발생하는지 검증합니다.

step2(get_flashranker)는 래퍼 획득만으로는 ONNX InferenceSession이 뜨지 않아
첫 쿼리가 리랭킹 콜드 스타트(측정 rerank_ms=4744.8)를 지불합니다. 실제로
스코어링이 1회 발생하는지, 그리고 그 실패가 LLM 워밍을 막지 않는지 검증합니다.

헤르메틱: get_embedder/get_flashranker/get_llm 3개를 모두 스텁하고 flashrank는
가짜 모듈로 주입 — 실 Ollama/모델/네트워크 호출 없이 CI(Ollama 부재)에서도
green이어야 합니다.
"""

import sys
import types
from unittest.mock import AsyncMock, MagicMock

import pytest

import core.pipeline_builder as pb
from common.config import OLLAMA_NUM_CTX, OLLAMA_TOP_P
from core.model_loader import ModelManager


class _RecordingLLM:
    """invoke 호출을 기록하는 동기 fake (프리로드는 to_thread로 실행)."""

    def __init__(self) -> None:
        self.invoke_calls: list[tuple[str, dict]] = []

    def invoke(self, prompt: str, **kwargs) -> str:
        self.invoke_calls.append((prompt, kwargs))
        return "warmup ok"


class _BindRecordingLLM(_RecordingLLM):
    """bind(options=...)를 기록하고 워밍 invoke를 1회 수행하는 fake."""

    def __init__(self) -> None:
        super().__init__()
        self.bound_options: dict | None = None

    def bind(self, **kwargs):
        self.bound_options = kwargs
        return self


class _FakeEmbedder:
    """embed_query가 즉시 리스트를 반환하는 동기 fake (to_thread로 실행)."""

    def embed_query(self, text: str) -> list[float]:
        return [0.1, 0.2]


class _RecordingReranker:
    """rerank 호출을 기록하는 동기 fake (워밍은 to_thread로 실행)."""

    def __init__(self, error: BaseException | None = None) -> None:
        self.rerank_calls: list[tuple[str, list[dict]]] = []
        self._error = error

    def rerank(self, request) -> list[dict]:
        self.rerank_calls.append((request.query, request.passages))
        if self._error is not None:
            raise self._error
        return [{"id": 0, "score": 0.0}]


def _install_fake_flashrank(monkeypatch) -> None:
    """flashrank 미설치 환경에서도 RerankRequest를 쓸 수 있도록 가짜 모듈을 주입합니다."""

    class _Request:
        def __init__(self, query: str, passages: list[dict]) -> None:
            self.query = query
            self.passages = passages

    module = types.ModuleType("flashrank")
    module.__dict__["RerankRequest"] = _Request
    monkeypatch.setitem(sys.modules, "flashrank", module)


def _patch_model_manager(monkeypatch, llm_fake, reranker=None) -> None:
    """step 1(임베딩)/step 2(FlashRank)/step 3(LLM)을 모두 스텁합니다."""
    # The coordinator's use_* context managers build real models. Stub them so
    # a clean checkout cannot download FlashRank weights during unit tests.
    fake_coordinator = MagicMock()
    for name in ("use_embedder", "use_flashranker", "use_llm"):
        cm = getattr(fake_coordinator, name).return_value
        cm.__aenter__ = AsyncMock()
        cm.__aexit__ = AsyncMock(return_value=False)
    monkeypatch.setattr(pb, "get_resource_manager", lambda: fake_coordinator)
    monkeypatch.setattr(
        ModelManager,
        "get_embedder",
        AsyncMock(return_value=_FakeEmbedder()),
    )
    monkeypatch.setattr(
        ModelManager,
        "get_flashranker",
        AsyncMock(return_value=reranker if reranker is not None else MagicMock()),
    )
    monkeypatch.setattr(ModelManager, "get_llm", AsyncMock(return_value=llm_fake))


@pytest.mark.asyncio
async def test_preload_warmup_invokes_llm_exactly_once_with_warmup(monkeypatch):
    """프리로드 step3에서 LLM.invoke가 정확히 1회, "warmup" 인자로 호출되는지 검증합니다."""
    recording_llm = _RecordingLLM()
    _patch_model_manager(monkeypatch, recording_llm)

    await pb._preload_model()

    assert len(recording_llm.invoke_calls) == 1
    prompt, _kwargs = recording_llm.invoke_calls[0]
    assert prompt == "warmup"


@pytest.mark.asyncio
async def test_preload_llm_warmup_caps_generation(monkeypatch):
    """워밍 추론이 실제 답변 생성을 점유하지 않도록 1토큰/무추론으로 제한한다."""
    recording_llm = _BindRecordingLLM()
    _patch_model_manager(monkeypatch, recording_llm)

    await pb._preload_model()

    assert recording_llm.bound_options == {
        "options": {
            "num_ctx": OLLAMA_NUM_CTX,
            "num_predict": 1,
            "temperature": 0.0,
            "top_p": OLLAMA_TOP_P,
        }
    }
    assert len(recording_llm.invoke_calls) == 1


@pytest.mark.asyncio
async def test_preload_warmup_matches_generation_num_ctx(monkeypatch):
    """워밍업이 실제 생성과 같은 num_ctx로 로드해야 Ollama 재로드를 피한다.

    회귀 배경: 워밍업이 num_ctx를 생략해 4096으로 로드되고, 첫 실제 질의가
    8192를 요구하면서 모델을 재로드해 TTFT가 17.5s까지 늘어났다.
    """
    recording_llm = _BindRecordingLLM()
    _patch_model_manager(monkeypatch, recording_llm)

    await pb._preload_model()

    assert recording_llm.bound_options is not None
    options = recording_llm.bound_options["options"]
    assert options["num_ctx"] == OLLAMA_NUM_CTX
    assert "think" not in options


@pytest.mark.asyncio
async def test_preload_warms_requested_model(monkeypatch):
    """프리로드는 요청된(세션 선택) 모델을 웜한다 — 기본 모델 하드코딩 금지."""
    recording_llm = _RecordingLLM()
    _patch_model_manager(monkeypatch, recording_llm)

    await pb._preload_model("custom-model-x")

    ModelManager.get_llm.assert_awaited_with("custom-model-x")
    assert len(recording_llm.invoke_calls) == 1
    prompt, _kwargs = recording_llm.invoke_calls[0]
    assert prompt == "warmup"


@pytest.mark.asyncio
async def test_preload_yields_when_user_is_generating(monkeypatch):
    """사용자 생성/빌드가 시작되면 프리로드는 모델 로드 전에 중단한다."""
    _patch_model_manager(monkeypatch, llm_fake=MagicMock())
    monkeypatch.setattr(
        pb.SessionManager,
        "get",
        lambda key, *args, **kwargs: key == "is_generating_answer",
    )

    await pb._preload_model()

    ModelManager.get_embedder.assert_not_awaited()


@pytest.mark.asyncio
async def test_preload_warmup_swallows_get_llm_failure(monkeypatch):
    """get_llm이 예외를 던져도 _preload_model이 재발생 없이 조용히 종료되는지 검증합니다."""
    _patch_model_manager(monkeypatch, llm_fake=MagicMock())
    monkeypatch.setattr(
        ModelManager,
        "get_llm",
        AsyncMock(side_effect=RuntimeError("ollama down")),
    )

    # 재발생하면 테스트가 실패합니다.
    await pb._preload_model()


@pytest.mark.asyncio
async def test_preload_warmup_scores_flashranker_exactly_once(monkeypatch):
    """프리로드 step2가 FlashRank ONNX 세션을 실제 스코어링 1회로 확정하는지 검증합니다.

    get_flashranker()만으로는 파이썬 래퍼만 얻고 ONNX InferenceSession은 뜨지
    않으므로, 첫 쿼리가 리랭킹 콜드 스타트(측정 rerank_ms=4744.8)를 지불합니다.
    빈 passages는 즉시 반환되어 세션을 확정하지 못하므로 1건 이상을 넘겨야 합니다.
    """
    _install_fake_flashrank(monkeypatch)
    recording_ranker = _RecordingReranker()
    _patch_model_manager(monkeypatch, llm_fake=MagicMock(), reranker=recording_ranker)

    await pb._preload_model()

    assert len(recording_ranker.rerank_calls) == 1
    query, passages = recording_ranker.rerank_calls[0]
    assert query == "warmup"
    assert len(passages) >= 1


@pytest.mark.asyncio
async def test_preload_flashrank_failure_still_warms_llm(monkeypatch):
    """FlashRank 워밍이 실패해도 step3 LLM 워밍까지 진행되어야 합니다.

    FlashRank 워밍은 실제 스코어링을 수행하므로 이제 예외를 던질 수 있습니다.
    이것이 바깥 try/except로만 처리되면 LLM 워밍이 건너뛰어져 첫 쿼리 지연이
    재발하므로, step2가 자체 try/except로 격리되었는지 검증합니다.
    """
    _install_fake_flashrank(monkeypatch)
    recording_llm = _RecordingLLM()
    failing_ranker = _RecordingReranker(error=RuntimeError("onnx session failed"))
    _patch_model_manager(monkeypatch, llm_fake=recording_llm, reranker=failing_ranker)

    await pb._preload_model()

    assert len(failing_ranker.rerank_calls) == 1
    assert len(recording_llm.invoke_calls) == 1


@pytest.mark.asyncio
async def test_preload_resumes_flashrank_and_llm_after_user_busy_clears(monkeypatch):
    """FlashRank 단계에서 사용자가 바쁘면 대기하다 idle이 되면 해당 단계부터 재개한다.

    회귀 배경: yield-abort가 early return으로 LLM 워밍까지 건너뛰고 one-shot
    플래그가 소진되어, 첫 실제 리랭킹이 콜드 스타트(약 5s)를 지불했다.
    """
    _install_fake_flashrank(monkeypatch)
    recording_ranker = _RecordingReranker()
    recording_llm = _RecordingLLM()
    _patch_model_manager(monkeypatch, llm_fake=recording_llm, reranker=recording_ranker)
    monkeypatch.setattr(pb, "is_test_env", lambda: False)
    monkeypatch.setattr(pb, "_PRELOAD_IDLE_POLL_S", 0.01)
    monkeypatch.setattr(pb, "_PRELOAD_IDLE_WAIT_DEADLINE_S", 5.0)
    busy_sequence = iter([False, True, True])

    def _busy(*flags):
        return next(busy_sequence, False)

    monkeypatch.setattr(pb.SessionManager, "any_session_flag", _busy)

    await pb._preload_model()

    assert len(recording_ranker.rerank_calls) == 1
    assert len(recording_llm.invoke_calls) == 1


@pytest.mark.asyncio
async def test_preload_deadline_abandon_resets_scheduled_flag(monkeypatch):
    """대기 데드라인 만료로 포기하면 다음 스케줄링에서 재시도할 수 있어야 한다."""
    _patch_model_manager(monkeypatch, llm_fake=MagicMock())
    monkeypatch.setattr(pb, "is_test_env", lambda: False)
    monkeypatch.setattr(pb, "_PRELOAD_IDLE_POLL_S", 0.01)
    monkeypatch.setattr(pb, "_PRELOAD_IDLE_WAIT_DEADLINE_S", 0.05)
    monkeypatch.setattr(pb, "_preload_scheduled", True)
    monkeypatch.setattr(pb.SessionManager, "any_session_flag", lambda *flags: True)

    await pb._preload_model()

    ModelManager.get_embedder.assert_not_awaited()
    assert pb._preload_scheduled is False
