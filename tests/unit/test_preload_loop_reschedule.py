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
    monkeypatch.setattr(pb, "_preload_task", None, raising=False)
    yield


def test_preload_reschedules_after_loop_replacement(monkeypatch):
    started: list[str] = []

    async def hanging_preload() -> None:
        started.append("loop1")
        await asyncio.sleep(3600)

    monkeypatch.setattr(pb, "_preload_model", hanging_preload)

    async def first_loop() -> None:
        await pb._schedule_model_preload()
        await pb._schedule_model_preload()
        await asyncio.sleep(0.1)

    asyncio.run(first_loop())
    assert started == ["loop1"]

    async def fast_preload() -> None:
        started.append("loop2")

    monkeypatch.setattr(pb, "_preload_model", fast_preload)

    async def second_loop() -> None:
        await pb._schedule_model_preload()
        await asyncio.sleep(0.1)

    asyncio.run(second_loop())
    assert started == ["loop1", "loop2"]


def test_preload_schedules_once_per_loop(monkeypatch):
    started: list[str] = []

    async def counting_preload() -> None:
        started.append("ran")

    monkeypatch.setattr(pb, "_preload_model", counting_preload)

    async def scenario() -> None:
        await pb._schedule_model_preload()
        await asyncio.sleep(0.05)
        await pb._schedule_model_preload()
        await asyncio.sleep(0.05)

    asyncio.run(scenario())
    assert started == ["ran"]
