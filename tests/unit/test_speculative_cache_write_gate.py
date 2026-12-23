"""Gate: an abandoned speculative generate must not write the query cache.

interrogate finding (2026-12-23): the speculative generate task runs the full
generate() node including the query-cache write at its tail. When grade routes
to transform, ``_reap_spec_entry`` cannot un-run a DONE task, so the abandoned
answer — generated from docs the grader marked IRRELEVANT — was persisted to
the query cache and replayed on the next identical query without retrieval,
grade, or verification. That violates the code's own contract: "the
speculative output must never reach the user" (``_grade_verify.py``,
``_speculative_gen.py``).

Fix under test: the speculative task defers its cache write; the adopting
generate node schedules it only once the answer is actually served.

Supported configuration under test (documented modes, non-default):
  - max_concurrent_inference >= 2 with the load-test gate passed
  - query cache enabled (runtime-toggleable feature)
"""

from __future__ import annotations

import asyncio
import contextlib
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.documents import Document

from core.graph._speculative_gen import _spec_registry

QUERY = "프랑스의 수도는 어디인가요?"
ANSWER = "GATE-SPEC-CACHE-ANSWER"

ANSWER_JSON = json.dumps(
    {
        "final_answer": ANSWER,
        "citations": [{"doc_id": "docA", "anchor": "수도"}],
        "confidence": 0.95,
    },
    ensure_ascii=False,
)


class _FakeChunk:
    def __init__(self, content: str) -> None:
        self.content = content
        self.response_metadata: dict = {}


class FakeCacheManager:
    """Records query-cache writes; replays them on get (semantic hit stub)."""

    def __init__(self) -> None:
        self.sets: list[tuple[str, dict]] = []

    async def set(self, key, value, **kwargs):
        self.sets.append((key, value))

    async def get(self, key, **kwargs):
        for k, v in self.sets:
            if k == key:
                return v
        return None


def _mock_session():
    sess = MagicMock()
    sess.return_value.__aenter__ = AsyncMock()
    sess.return_value.__aexit__ = AsyncMock()
    return sess


def _make_llm(is_relevant: bool, grade_delay: float):
    """grade: delayed JSON verdict; generate: fast structured-JSON stream."""
    llm = MagicMock()
    jllm = AsyncMock()

    async def grade_ainvoke(prompt, config=None):
        await asyncio.sleep(grade_delay)
        return SimpleNamespace(
            content=json.dumps(
                {
                    "action": "generate" if is_relevant else "rewrite",
                    "is_relevant": is_relevant,
                    "relevant_entities": [],
                    "reason": "관련 있음" if is_relevant else "문서가 질문과 무관함",
                    "optimized_query": None if is_relevant else "프랑스 수도",
                },
                ensure_ascii=False,
            )
        )

    jllm.ainvoke.side_effect = grade_ainvoke

    async def gen_astream(messages, config=None):
        for piece in (ANSWER_JSON[:40], ANSWER_JSON[40:90], ANSWER_JSON[90:]):
            yield _FakeChunk(piece)

    jllm.astream = gen_astream
    llm.bind.return_value = jllm
    llm._convert_chunk_to_thought_and_content = lambda c: (c.content, "")
    return llm


def _state_and_config(is_relevant: bool, grade_delay: float, thread_id: str, sid: str):
    docs = [
        Document(
            page_content="프랑스의 수도는 파리입니다.",
            metadata={
                "doc_id": "docA",
                "rerank_score": 0.30,
                "rerank_engine": "flashrank",
            },
        )
    ]
    state = {
        "input": QUERY,
        "relevant_docs": docs,
        "retry_count": 0,
        "is_cached": False,
        "intent": "rag",
    }
    config = {
        "configurable": {
            "llm": _make_llm(is_relevant, grade_delay),
            "thread_id": thread_id,
            "session_id": sid,
            "file_hash": "gate-hash-1",
        }
    }
    return state, config


@pytest.fixture(autouse=True)
def _clear_spec_registry():
    _spec_registry.clear()
    yield
    _spec_registry.clear()


@contextlib.contextmanager
def _open_supported_mode(fake_cache: FakeCacheManager):
    """Enter the documented supported mode: overlap on + query cache on."""
    from core.graph import _generate as gen_mod

    with (
        patch("core.graph._speculative_gen.MAX_CONCURRENT_INFERENCE", 2),
        patch("core.resource_manager.MAX_CONCURRENT_INFERENCE", 2),
        patch("core.resource_manager.INFERENCE_CONCURRENCY_LOAD_TESTED", True),
        patch("core.resource_manager.host_pressure_exceeded", lambda: False),
        patch.object(gen_mod, "QUERY_CACHE_ENABLED", True),
        patch.object(gen_mod, "get_cache_manager", lambda: fake_cache),
        patch.object(gen_mod, "_ensure_query_cache_embedder", AsyncMock()),
        patch(
            "core.graph._grade_verify.ModelManager.inference_session", _mock_session()
        ),
        patch("core.graph._generate.ModelManager.inference_session", _mock_session()),
    ):
        yield


@pytest.mark.asyncio
async def test_abandoned_speculative_generate_schedules_no_cache_write():
    """route=transform: the abandoned answer must never reach the cache."""
    fake_cache = FakeCacheManager()
    # The grade delay lets the fast speculative task COMPLETE before the
    # verdict — the exact race that leaked the abandoned answer pre-fix.
    state, config = _state_and_config(
        is_relevant=False,
        grade_delay=1.0,
        thread_id="gate-thread-transform",
        sid="gate-sess-transform",
    )

    from core.graph._grade_verify import grade_documents

    with _open_supported_mode(fake_cache):
        grade_result = await grade_documents(state, config, writer=None)
        assert grade_result["route"] == "transform", grade_result

        # Grace window long enough for a (buggy) write scheduled by the
        # completed speculative task to land.
        await asyncio.sleep(2.5)

    assert fake_cache.sets == [], (
        "abandoned speculative generate leaked into the query cache: "
        f"{[v.get('response') for _, v in fake_cache.sets]}"
    )


@pytest.mark.asyncio
async def test_adopted_speculative_generate_writes_served_answer_once():
    """route=generate: the served answer is cached exactly once (warm cache kept)."""
    fake_cache = FakeCacheManager()
    state, config = _state_and_config(
        is_relevant=True,
        grade_delay=0.1,
        thread_id="gate-thread-adopt",
        sid="gate-sess-adopt",
    )

    from core.graph._generate import generate
    from core.graph._grade_verify import grade_documents

    dispatched: list[tuple[str, dict]] = []

    async def fake_dispatch(name, data, config=None):
        dispatched.append((name, data))

    with _open_supported_mode(fake_cache):
        with patch(
            "core.graph._generate.adispatch_custom_event", side_effect=fake_dispatch
        ):
            grade_result = await grade_documents(state, config, writer=None)
            assert grade_result["route"] == "generate", grade_result

            result = await generate(state, config, writer=MagicMock())

            # The adopted answer is what the user gets.
            assert result["response"] == ANSWER

            for _ in range(100):
                if fake_cache.sets:
                    break
                await asyncio.sleep(0.05)

    assert len(fake_cache.sets) == 1, (
        "expected exactly one cache write for the served answer, got "
        f"{len(fake_cache.sets)}: {[v.get('response') for _, v in fake_cache.sets]}"
    )
    _key, value = fake_cache.sets[0]
    assert value["response"] == ANSWER
    assert value["confidence"] >= 0.85
