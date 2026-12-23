"""Root cause: first-answer TTFT spike (75-131s, 2026-12-04 logs).

``_preload_model`` warmed the LLM *concurrently* with the first ``_generate``
on the same Ollama model. The warmup took only ``use_llm`` (model pinning) but
not the ``ModelManager.inference_session`` semaphore (max_concurrent_inference=1),
so two requests piled into one Ollama slot while the model was still cold
loading; warmup itself could burn its full OLLAMA_TIMEOUT, and the first real
answer's TTFT stretched to match. The LLM warmup must run inside
``ModelManager.inference_session()`` so it serializes against user inference.
"""

import contextlib
from unittest.mock import AsyncMock, MagicMock

import pytest

import core.pipeline_builder as pb
from core.model_loader import ModelManager


class _RecordingLLM:
    """Synchronous fake; records invoke order relative to inference session."""

    def __init__(self, events: list[str]) -> None:
        self.events = events
        self.invoke_calls: list[str] = []

    def bind(self, **kwargs):
        return self

    def invoke(self, prompt: str, **kwargs) -> str:
        self.events.append("invoke")
        self.invoke_calls.append(prompt)
        return "warmup ok"


def _patch_pipeline(monkeypatch, llm: _RecordingLLM) -> None:
    """Stub embedder / FlashRank / LLM + coordinator; keep ordering observable."""
    fake_coordinator = MagicMock()
    for name in ("use_embedder", "use_flashranker", "use_llm"):
        cm = getattr(fake_coordinator, name).return_value
        cm.__aenter__ = AsyncMock()
        cm.__aexit__ = AsyncMock(return_value=False)
    monkeypatch.setattr(pb, "get_resource_manager", lambda: fake_coordinator)
    monkeypatch.setattr(pb.SessionManager, "any_session_flag", lambda *a, **k: False)
    monkeypatch.setattr(
        ModelManager, "get_embedder", AsyncMock(return_value=MagicMock())
    )
    monkeypatch.setattr(
        ModelManager, "get_flashranker", AsyncMock(return_value=MagicMock())
    )
    monkeypatch.setattr(ModelManager, "get_llm", AsyncMock(return_value=llm))
    monkeypatch.setattr("core.model_loader.warmup_flashranker", AsyncMock())


@pytest.mark.asyncio
async def test_preload_llm_warmup_holds_inference_session(monkeypatch):
    """LLM 워밍 추론은 inference_session 안에서 실행되어야 한다(사용자 추론과 직렬화)."""
    events: list[str] = []
    llm = _RecordingLLM(events)
    _patch_pipeline(monkeypatch, llm)

    @contextlib.asynccontextmanager
    async def fake_inference_session():
        events.append("acquire")
        yield
        events.append("release")

    monkeypatch.setattr(
        ModelManager,
        "inference_session",
        staticmethod(lambda: fake_inference_session()),
    )

    await pb._preload_model()

    assert llm.invoke_calls == ["warmup"], llm.invoke_calls
    assert events == ["acquire", "invoke", "release"], events
