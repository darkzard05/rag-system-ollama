"""빌드 시 FlashRank 워밍 보장 회귀 테스트.

빌드 후 프리로드(_schedule_model_preload)는 비차단이고 사용자 쿼리가 시작되면
FlashRank 단계를 양보한다. 그래서 빌드 직후 첫 쿼리가 FlashRank 콜드 로드
(~1.8s)를 지불했다. PipelineBuilder.build가 FlashRank 워밍을 빌드 시작과
동시에 띄워 빌드 반환 전에 완료를 기다리는지 검증한다.
"""

from __future__ import annotations

import asyncio
import sys
import types
from unittest.mock import AsyncMock, MagicMock

import pytest

import core.pipeline_builder as pb
from core._loaders import warmup_flashranker
from core.model_loader import ModelManager
from core.pipeline_builder import PipelineBuilder


class _RecordingReranker:
    def __init__(self) -> None:
        self.rerank_calls: list[tuple[str, list[dict]]] = []

    def rerank(self, request) -> list[dict]:
        self.rerank_calls.append((request.query, request.passages))
        return [{"id": 0, "score": 0.0}]


def _install_fake_flashrank(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Request:
        def __init__(self, query: str, passages: list[dict]) -> None:
            self.query = query
            self.passages = passages

    module = types.ModuleType("flashrank")
    module.__dict__["RerankRequest"] = _Request
    monkeypatch.setitem(sys.modules, "flashrank", module)


def _fake_coordinator() -> MagicMock:
    coordinator = MagicMock()
    cm = coordinator.use_flashranker.return_value
    cm.__aenter__ = AsyncMock(return_value=None)
    cm.__aexit__ = AsyncMock(return_value=False)
    return coordinator


@pytest.mark.asyncio
async def test_build_starts_and_awaits_flashrank_warmup(monkeypatch) -> None:
    monkeypatch.setattr(pb, "is_test_env", lambda: False)
    warmup_started = asyncio.Event()
    warmup_release = asyncio.Event()
    warmup_done = False

    async def fake_warmup() -> None:
        nonlocal warmup_done
        warmup_started.set()
        await warmup_release.wait()
        warmup_done = True

    async def fake_build_impl(*args, **kwargs):
        # 워밍이 빌드와 동시에 시작됐는지 확인한다.
        await warmup_started.wait()
        return ("done", False)

    monkeypatch.setattr(pb, "_warmup_flashranker_for_build", fake_warmup)
    builder = PipelineBuilder(session_id="flashrank-build-await-sid")
    monkeypatch.setattr(builder, "_build_impl", fake_build_impl)

    build_task = asyncio.create_task(
        builder.build(
            file_path="/tmp/fake.pdf",
            file_name="fake.pdf",
            embedder=object(),
            file_hash="hash-flashrank-await",
        )
    )
    await warmup_started.wait()
    await asyncio.sleep(0.01)
    assert not build_task.done()
    assert not warmup_done

    warmup_release.set()
    result = await build_task

    assert result == ("done", False)
    assert warmup_done


@pytest.mark.asyncio
async def test_build_cancels_flashrank_warmup_when_build_fails(monkeypatch) -> None:
    monkeypatch.setattr(pb, "is_test_env", lambda: False)
    warmup_started = asyncio.Event()
    warmup_cancelled = False

    async def hanging_warmup() -> None:
        nonlocal warmup_cancelled
        warmup_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            warmup_cancelled = True
            raise

    async def failing_build_impl(*args, **kwargs):
        await warmup_started.wait()
        raise RuntimeError("build boom")

    monkeypatch.setattr(pb, "_warmup_flashranker_for_build", hanging_warmup)
    builder = PipelineBuilder(session_id="flashrank-build-cancel-sid")
    monkeypatch.setattr(builder, "_build_impl", failing_build_impl)

    with pytest.raises(RuntimeError, match="build boom"):
        await builder.build(
            file_path="/tmp/fake.pdf",
            file_name="fake.pdf",
            embedder=object(),
            file_hash="hash-flashrank-cancel",
        )

    assert warmup_cancelled is True


@pytest.mark.asyncio
async def test_build_flashrank_warmup_helper_uses_warmup_owner(monkeypatch) -> None:
    ranker = _RecordingReranker()
    coordinator = _fake_coordinator()
    monkeypatch.setattr(pb, "get_resource_manager", lambda: coordinator)
    monkeypatch.setattr(ModelManager, "get_flashranker", AsyncMock(return_value=ranker))
    warmup_mock = AsyncMock()
    monkeypatch.setattr("core.model_loader.warmup_flashranker", warmup_mock)

    await pb._warmup_flashranker_for_build()

    ModelManager.get_flashranker.assert_awaited_once()
    warmup_mock.assert_awaited_once_with(ranker)
    coordinator.use_flashranker.assert_called_once_with(ranker=ranker)


@pytest.mark.asyncio
async def test_build_flashrank_warmup_helper_isolates_failure(
    monkeypatch, caplog
) -> None:
    coordinator = _fake_coordinator()
    monkeypatch.setattr(pb, "get_resource_manager", lambda: coordinator)
    monkeypatch.setattr(
        ModelManager,
        "get_flashranker",
        AsyncMock(side_effect=RuntimeError("onnx failed")),
    )

    # 빌드 경로를 막지 않도록 예외를 전파하지 않는다.
    await pb._warmup_flashranker_for_build()

    assert "FlashRank 워밍 실패" in caplog.text


@pytest.mark.asyncio
async def test_warmup_flashranker_is_idempotent_per_ranker(monkeypatch) -> None:
    _install_fake_flashrank(monkeypatch)
    ranker = _RecordingReranker()

    await warmup_flashranker(ranker)
    await warmup_flashranker(ranker)

    assert len(ranker.rerank_calls) == 1

    other_ranker = _RecordingReranker()
    await warmup_flashranker(other_ranker)
    assert len(other_ranker.rerank_calls) == 1
