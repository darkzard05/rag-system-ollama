"""preprocess query-condensation wiring tests (context-aware retrieval).

The pipeline is stateless per query (chat_history channel dropped; absence
pinned by test_checkpoint_thread_cleanup). These tests pin the condensation
contract added on top:

- an anaphoric follow-up with history is condensed via the session LLM and
  the condensed query replaces the ``input`` channel (so retrieve/grade/
  generate and the query-cache write path share one key);
- every failure mode (no LLM, empty history, LLM error, disabled config,
  self-contained query, greeting) falls back to the raw query with NO LLM
  call, preserving the previous stateless behavior exactly;
- the current turn's user message is excluded from the history block;
- ``short_query`` reflects the query actually used for retrieval.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from common.config import OLLAMA_NUM_CTX
from core.graph._retrieval import preprocess
from core.session import SessionManager


class MockWriter:
    """preprocess의 StreamWriter 키워드 인자를 대체하는 모의 객체."""

    def __call__(self, data: object, *, step: int | None = None) -> None:
        return None


@asynccontextmanager
async def _fake_inference_session(*args, **kwargs):
    yield


def _mock_llm(content: str | None = None, *, error: Exception | None = None):
    """bind(reasoning=..., options=...) → ainvoke(prompt) 체인을 모의한다."""
    inner = MagicMock()
    if error is not None:
        inner.ainvoke = AsyncMock(side_effect=error)
    else:
        inner.ainvoke = AsyncMock(
            return_value=SimpleNamespace(content=content if content is not None else "")
        )
    llm = MagicMock()
    llm.bind = MagicMock(return_value=inner)
    return llm, inner


def _seed_history(sid: str, turns: list[tuple[str, str]]) -> None:
    SessionManager.set_session_id(sid)
    for role, content in turns:
        SessionManager.add_message(role, content, session_id=sid)


async def _run(sid: str, query: str, llm) -> dict:
    state = {"input": query}
    config = {"configurable": {"llm": llm}} if llm is not None else {"configurable": {}}
    with patch(
        "core.model_loader.ModelManager.inference_session", _fake_inference_session
    ):
        return await preprocess(state, config, writer=MockWriter())


class TestCondensationFires:
    async def test_anaphoric_query_with_history_is_condensed(self):
        sid = "condense-fire-sid"
        _seed_history(
            sid,
            [
                ("user", "What is CM3?"),
                ("assistant", "CM3 is a multimodal model."),
                ("user", "그거 더 설명해줘"),  # current turn query
            ],
        )
        llm, inner = _mock_llm("CM3의 내부 아키텍처를 더 자세히 설명해줘")

        result = await _run(sid, "그거 더 설명해줘", llm)

        assert result["input"] == "CM3의 내부 아키텍처를 더 자세히 설명해줘"
        prompt = inner.ainvoke.call_args[0][0]
        assert "What is CM3?" in prompt
        assert "CM3 is a multimodal model." in prompt

    async def test_condense_bind_requests_generation_num_ctx(self):
        """The condensation request must carry the same num_ctx as generate/grade.

        langchain-ollama sends ONLY the bound ``options`` dict (instance fields
        are not merged), so a condense bind without ``num_ctx`` reaches Ollama
        with its default context: the runner prewarmed at OLLAMA_NUM_CTX is
        torn down and reloaded at the default, then the next grade/generate
        call reloads it again — two full model reloads per context-dependent
        follow-up that waste the startup prewarm.
        """
        sid = "condense-numctx-sid"
        _seed_history(
            sid,
            [
                ("user", "What is CM3?"),
                ("assistant", "CM3 is a multimodal model."),
                ("user", "그거 더 설명해줘"),
            ],
        )
        llm, _inner = _mock_llm("CM3의 내부 아키텍처를 더 자세히 설명해줘")

        await _run(sid, "그거 더 설명해줘", llm)

        bind_kwargs = llm.bind.call_args.kwargs
        assert bind_kwargs.get("options", {}).get("num_ctx") == OLLAMA_NUM_CTX, (
            "condense bind must pin num_ctx to OLLAMA_NUM_CTX like the warmup, "
            "grade, and generate binds (see test_grade_context_bind)"
        )

    async def test_current_turn_query_is_excluded_from_history_block(self):
        sid = "condense-excl-sid"
        query = "그거 더 설명해줘"
        _seed_history(
            sid,
            [("user", "What is CM3?"), ("assistant", "A model."), ("user", query)],
        )
        llm, inner = _mock_llm("독립 질문")

        await _run(sid, query, llm)

        prompt = inner.ainvoke.call_args[0][0]
        # The current query must appear exactly once — in the [현재 질문] slot,
        # never duplicated into the history block.
        assert prompt.count(query) == 1

    async def test_short_query_reflects_condensed_length(self):
        sid = "condense-short-sid"
        _seed_history(sid, [("user", "What is CM3?"), ("user", "그거?")])
        llm, _ = _mock_llm("CM3가 무엇인지 설명해줘")

        result = await _run(sid, "그거?", llm)

        assert result["input"] == "CM3가 무엇인지 설명해줘"
        assert result["short_query"] is False


class TestCondensationFallbacks:
    async def test_no_llm_keeps_raw_query(self):
        sid = "condense-nollm-sid"
        _seed_history(sid, [("user", "What is CM3?"), ("user", "그거 더 설명해줘")])

        result = await _run(sid, "그거 더 설명해줘", None)

        assert result["input"] == "그거 더 설명해줘"

    async def test_llm_error_keeps_raw_query(self):
        sid = "condense-err-sid"
        _seed_history(sid, [("user", "What is CM3?"), ("user", "그거 더 설명해줘")])
        llm, _ = _mock_llm(error=RuntimeError("ollama down"))

        result = await _run(sid, "그거 더 설명해줘", llm)

        assert result["input"] == "그거 더 설명해줘"

    async def test_empty_history_skips_llm_call(self):
        sid = "condense-nohist-sid"
        llm, inner = _mock_llm("unused")

        result = await _run(sid, "그거 더 설명해줘", llm)

        assert result["input"] == "그거 더 설명해줘"
        inner.ainvoke.assert_not_awaited()

    async def test_self_contained_query_skips_llm_call(self):
        sid = "condense-selfcontained-sid"
        _seed_history(sid, [("user", "What is CM3?")])
        llm, inner = _mock_llm("unused")

        result = await _run(sid, "What is CM3?", llm)

        assert result["input"] == "What is CM3?"
        inner.ainvoke.assert_not_awaited()

    async def test_greeting_query_skips_condensation(self):
        sid = "condense-greet-sid"
        _seed_history(sid, [("user", "hi"), ("assistant", "hello!"), ("user", "안녕")])
        llm, inner = _mock_llm("unused")

        result = await _run(sid, "안녕", llm)

        assert result["input"] == "안녕"
        inner.ainvoke.assert_not_awaited()

    async def test_disabled_config_skips_llm_call(self):
        sid = "condense-disabled-sid"
        _seed_history(sid, [("user", "What is CM3?"), ("user", "그거 더 설명해줘")])
        llm, inner = _mock_llm("unused")

        with patch(
            "core.graph._retrieval.QUERY_CONDENSATION_CONFIG", {"enabled": False}
        ):
            result = await _run(sid, "그거 더 설명해줘", llm)

        assert result["input"] == "그거 더 설명해줘"
        inner.ainvoke.assert_not_awaited()

    async def test_short_query_keeps_raw_length_without_llm(self):
        sid = "condense-short-raw-sid"
        _seed_history(sid, [("user", "그거?")])

        result = await _run(sid, "그거?", None)

        assert result["input"] == "그거?"
        assert result["short_query"] is True


class TestOwnershipPin:
    def test_preprocess_delegates_to_single_owner_classifier(self):
        src = (
            Path(__file__).resolve().parents[2]
            / "src"
            / "core"
            / "graph"
            / "_retrieval.py"
        ).read_text(encoding="utf-8")
        assert "is_context_dependent(query)" in src, (
            "preprocess must delegate the context-dependence decision to "
            "common.query_signals.is_context_dependent (no inline patterns)"
        )
