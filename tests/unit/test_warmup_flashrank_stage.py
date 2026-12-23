"""시작 프리웜(_warmup_models)의 FlashRank 단계 검증.

회귀 배경: 빌드 후 프리로드(_schedule_model_preload)는 사용자 작업이 있으면
FlashRank 단계를 양보한다. 그 사이 빌드→즉시 쿼리 흐름의 첫 쿼리가 리랭킹
콜드 스타트를 직접 지불했다(측정: 프리로드 양보 로그와 함께 첫 검색에서
rerank_ex_ms=4756.6; 콜드 범위 3.2~4.8s, 스테디 웜 2.3~2.5s).
시작 프리웜이 ONNX 세션을 실질 스코어링 1회로 확정하면 첫 쿼리가 콜드
비용을 지불하지 않는다.

헤르메틱: get_embedder/get_flashranker/get_llm 스텁 + 가짜 flashrank 모듈 —
실 Ollama/모델/네트워크 없이 CI에서도 green이어야 한다.
"""

from __future__ import annotations

import sys
import types
from unittest.mock import AsyncMock

import pytest

import core._loaders as loaders_mod
from core.model_loader import ModelManager, _warmup_models
from core.session import SessionManager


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


class _FakeEmbedder:
    """embed_query/aembed_query가 즉시 리스트를 반환하는 동기 fake."""

    def embed_query(self, text: str) -> list[float]:
        return [0.1, 0.2]

    async def aembed_query(self, text: str) -> list[float]:
        return [0.1, 0.2]


class _RecordingLLM:
    """ainvoke 호출을 기록하는 동기 fake (bind는 그대로 self 반환)."""

    def __init__(self) -> None:
        self.invoke_calls: list[str] = []

    def bind(self, **kwargs) -> _RecordingLLM:
        return self

    async def ainvoke(self, prompt: str, **kwargs) -> str:
        self.invoke_calls.append(prompt)
        return "warmup ok"


def _install_fake_flashrank(monkeypatch: pytest.MonkeyPatch) -> None:
    """flashrank 미설치 환경에서도 RerankRequest를 쓸 수 있도록 가짜 모듈을 주입."""

    class _Request:
        def __init__(self, query: str, passages: list[dict]) -> None:
            self.query = query
            self.passages = passages

    module = types.ModuleType("flashrank")
    module.__dict__["RerankRequest"] = _Request
    monkeypatch.setitem(sys.modules, "flashrank", module)


def _patch_warmup_deps(
    monkeypatch: pytest.MonkeyPatch,
    *,
    reranker: _RecordingReranker,
    llm: _RecordingLLM,
    busy_sequence: list[bool] | None = None,
) -> AsyncMock:
    """Ollama 가용성과 모델 3종 getter를 스텁; busy 시퀀스로 양보 동작 제어."""
    monkeypatch.setattr(loaders_mod, "_is_ollama_server_up", lambda: True)
    monkeypatch.setattr(
        ModelManager, "get_embedder", AsyncMock(return_value=_FakeEmbedder())
    )
    get_flashranker = AsyncMock(return_value=reranker)
    monkeypatch.setattr(ModelManager, "get_flashranker", get_flashranker)
    monkeypatch.setattr(ModelManager, "get_llm", AsyncMock(return_value=llm))
    busy_iter = iter(busy_sequence) if busy_sequence is not None else iter([])
    monkeypatch.setattr(
        SessionManager,
        "any_session_flag",
        staticmethod(lambda *flags: next(busy_iter, False)),
    )
    return get_flashranker


@pytest.mark.asyncio
async def test_startup_warmup_scores_flashranker_exactly_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """시작 프리웜이 FlashRank ONNX 세션을 실질 스코어링 정확히 1회로 확정한다.

    get_flashranker()만으로는 파이썬 래퍼일 뿐이라 첫 쿼리가 리랭킹 콜드
    스타트를 지불한다. 빈 passages는 즉시 반환되어 세션을 확정하지 못하므로
    1건 이상이어야 하며, FlashRank 단계가 LLM 워밍을 막으면 안 된다.
    """
    _install_fake_flashrank(monkeypatch)
    reranker = _RecordingReranker()
    llm = _RecordingLLM()
    _patch_warmup_deps(monkeypatch, reranker=reranker, llm=llm)

    outcome = await _warmup_models()

    assert outcome == "completed"
    assert len(reranker.rerank_calls) == 1
    query, passages = reranker.rerank_calls[0]
    assert query == "warmup"
    assert len(passages) >= 1
    assert llm.invoke_calls == ["warmup"]


@pytest.mark.asyncio
async def test_startup_warmup_flashrank_failure_still_warms_llm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FlashRank 워밍 실패(의존성 부재/ONNX 실패 포함)는 격리되어 LLM 워밍이 계속된다."""
    _install_fake_flashrank(monkeypatch)
    reranker = _RecordingReranker(error=RuntimeError("onnx session failed"))
    llm = _RecordingLLM()
    _patch_warmup_deps(monkeypatch, reranker=reranker, llm=llm)

    outcome = await _warmup_models()

    assert outcome == "completed"
    assert len(reranker.rerank_calls) == 1
    assert llm.invoke_calls == ["warmup"]


@pytest.mark.asyncio
async def test_startup_warmup_yields_flashrank_when_user_busy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FlashRank/LLM 단계에서 사용자가 바쁘면 양보한다 (재시도 오케스트레이터가 재제출)."""
    _install_fake_flashrank(monkeypatch)
    reranker = _RecordingReranker()
    llm = _RecordingLLM()
    get_flashranker = _patch_warmup_deps(
        monkeypatch, reranker=reranker, llm=llm, busy_sequence=[False, True]
    )

    outcome = await _warmup_models()

    assert outcome == "yielded"
    get_flashranker.assert_not_awaited()
    assert llm.invoke_calls == []
