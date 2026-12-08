"""A faulted adopted speculative task must fall back to sequential generate.

Behavior under test: when a speculative generate task fails (or is
cancelled) after adoption, generate() continues on the normal
sequential path instead of propagating the speculative failure.
Cancelling the adopting caller itself still propagates.
"""

import asyncio

import pytest

from core.graph._generate import generate
from core.graph._speculative_gen import _SpecGenerate, _spec_registry

THREAD = "spec-fallback-thread"
CONFIG = {"configurable": {"thread_id": THREAD, "session_id": "s1", "llm": None}}


async def test_faulted_adopted_spec_falls_back_to_sequential() -> None:
    async def boom() -> dict:
        await asyncio.sleep(0.05)
        raise RuntimeError("spec LLM blew up")

    task = asyncio.ensure_future(boom())
    _spec_registry[THREAD] = _SpecGenerate(task=task, buffer=[])
    try:
        result = await generate({}, CONFIG, writer=None)
    finally:
        _spec_registry.pop(THREAD, None)

    # Sequential path with no LLM configured returns its guidance dict
    # instead of raising the speculative failure.
    assert "LLM" in result["response"]


async def test_cancelled_adopted_spec_falls_back_to_sequential() -> None:
    async def hang() -> dict:
        await asyncio.sleep(3600)
        return {}

    task = asyncio.ensure_future(hang())
    _spec_registry[THREAD] = _SpecGenerate(task=task, buffer=[])
    loop = asyncio.get_running_loop()
    loop.call_later(0.05, task.cancel)
    try:
        result = await generate({}, CONFIG, writer=None)
    finally:
        _spec_registry.pop(THREAD, None)

    assert "LLM" in result["response"]


async def test_cancelling_adopter_still_propagates() -> None:
    async def hang() -> dict:
        await asyncio.sleep(3600)
        return {}

    task = asyncio.ensure_future(hang())
    _spec_registry[THREAD] = _SpecGenerate(task=task, buffer=[])
    try:
        gen_task = asyncio.ensure_future(generate({}, CONFIG, writer=None))
        await asyncio.sleep(0.05)
        gen_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await gen_task
    finally:
        _spec_registry.pop(THREAD, None)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
