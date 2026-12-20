"""Model preload scheduling must survive an event-loop replacement.

Behavior under test: _schedule_model_preload runs the real scheduling
logic (only is_test_env and the preload body are stubbed). After the
first loop closes mid-preload, scheduling again on a new loop must
start the preload instead of being blocked by the dead loop's flag,
while repeated scheduling on the same loop stays once-only.
"""

import asyncio

import pytest

import core.pipeline_builder as pb


@pytest.fixture(autouse=True)
def _reset_preload_state(monkeypatch):
    monkeypatch.setattr(pb, "is_test_env", lambda: False)
    monkeypatch.setattr(pb, "_preload_lock", None)
    monkeypatch.setattr(pb, "_preload_loop", None)
    monkeypatch.setattr(pb, "_preload_scheduled", False)
    monkeypatch.setattr(pb, "_preload_target_model", None)
    monkeypatch.setattr(pb, "_preload_task", None, raising=False)
    yield


def test_preload_reschedules_after_loop_replacement(monkeypatch):
    started: list[str] = []

    async def hanging_preload(model_name: str | None = None) -> None:
        started.append("loop1")
        await asyncio.sleep(3600)

    monkeypatch.setattr(pb, "_preload_model", hanging_preload)

    async def first_loop() -> None:
        await pb._schedule_model_preload()
        await pb._schedule_model_preload()
        await asyncio.sleep(0.1)

    asyncio.run(first_loop())
    assert started == ["loop1"]

    async def fast_preload(model_name: str | None = None) -> None:
        started.append("loop2")

    monkeypatch.setattr(pb, "_preload_model", fast_preload)

    async def second_loop() -> None:
        await pb._schedule_model_preload()
        await asyncio.sleep(0.1)

    asyncio.run(second_loop())
    assert started == ["loop1", "loop2"]


def test_preload_schedules_once_per_loop(monkeypatch):
    started: list[str] = []

    async def counting_preload(model_name: str | None = None) -> None:
        started.append("ran")

    monkeypatch.setattr(pb, "_preload_model", counting_preload)

    async def scenario() -> None:
        await pb._schedule_model_preload()
        await asyncio.sleep(0.05)
        await pb._schedule_model_preload()
        await asyncio.sleep(0.05)

    asyncio.run(scenario())
    assert started == ["ran"]


def test_preload_reschedules_for_different_target_model(monkeypatch):
    """다른 대상 모델(세션 선택)은 재스케줄링해야 한다 — 가드는 루프×모델당 1회.

    회귀 배경: 프로세스/루프당 1회 하드 가드 + 기본 모델 하드코딩 때문에
    비기본 모델을 선택한 세션의 빌드가 마무리되어도 그 모델은 영원히
    프리로드되지 않아 첫 쿼리가 항상 콜드 스타트를 지불했다.
    """
    from common.config import DEFAULT_OLLAMA_MODEL

    started: list[str] = []

    async def recording_preload(model_name: str | None = None) -> None:
        started.append(model_name or DEFAULT_OLLAMA_MODEL)

    monkeypatch.setattr(pb, "_preload_model", recording_preload)

    async def scenario() -> None:
        await pb._schedule_model_preload()  # 기본 모델 대상
        await asyncio.sleep(0.05)
        await pb._schedule_model_preload()  # 같은 대상 -> 스킵
        await pb._schedule_model_preload("model-b")  # 다른 대상 -> 스케줄
        await asyncio.sleep(0.05)
        await pb._schedule_model_preload("model-b")  # 현재 대상과 동일 -> 스킵

    asyncio.run(scenario())
    assert started == [DEFAULT_OLLAMA_MODEL, "model-b"]
