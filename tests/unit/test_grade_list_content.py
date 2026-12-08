"""Grade parsing must accept list-shaped LLM content.

Behavior under test: an Anthropic-style content list
([{"type": "text", "text": "<json>"}]) returned by the grade LLM is
coerced to text and parsed like a plain string response instead of
crashing the grade node with AttributeError.
"""

from types import SimpleNamespace

from langchain_core.documents import Document

import core.graph._grade_verify as gv
from core.graph._grade_verify import grade_documents, verify_answer
from core.session import SessionManager


class _ListContentLLM:
    def bind(self, **kwargs):
        return self

    async def ainvoke(self, prompt, config=None):
        return SimpleNamespace(
            content=[
                {
                    "type": "text",
                    "text": '{"action":"generate","is_relevant":true,"reason":"ok"}',
                }
            ]
        )


async def test_grade_documents_parses_list_content() -> None:
    SessionManager.reset()
    docs = [Document(page_content="alpha beta gamma delta epsilon zeta", metadata={})]
    state = {
        "input": "alpha beta?",
        "relevant_docs": docs,
        "retry_count": 0,
        "search_queries": [],
        "short_query": False,
        "is_cached": False,
        "intent": "rag",
    }
    config = {
        "configurable": {
            "llm": _ListContentLLM(),
            "session_id": "grade-list",
            "thread_id": "grade-list",
        }
    }

    out = await grade_documents(state, config, writer=None)

    assert out.get("route") == "generate"


class _ContentLLM:
    def __init__(self, content):
        self._content = content

    def bind(self, **kwargs):
        return self

    async def ainvoke(self, prompt, config=None):
        return SimpleNamespace(content=self._content)


async def test_verify_answer_parses_list_content(monkeypatch) -> None:
    monkeypatch.setattr(gv, "VERIFICATION_ENABLED", True)
    monkeypatch.setattr(gv, "VERIFICATION_SAMPLE_RATE", 1.0)
    SessionManager.reset()
    docs = [Document(page_content="alpha beta gamma delta epsilon zeta", metadata={})]
    state = {
        "input": "alpha beta?",
        "response": "alpha beta 감마",
        "relevant_docs": docs,
        "retry_count": 0,
    }
    faithful = [{"type": "text", "text": '{"faithful": true, "issues": []}'}]
    config = {
        "configurable": {
            "llm": _ContentLLM(faithful),
            "session_id": "verify-list",
            "thread_id": "verify-list",
        }
    }

    out = await verify_answer(state, config, writer=None)

    assert out.get("verification_route") == "end"
