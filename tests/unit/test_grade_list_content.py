"""Grade parsing must accept list-shaped LLM content.

Behavior under test: an Anthropic-style content list
([{"type": "text", "text": "<json>"}]) returned by the grade LLM is
coerced to text and parsed like a plain string response instead of
crashing the grade node with AttributeError.
"""

from types import SimpleNamespace

from langchain_core.documents import Document

from core.graph._grade_verify import grade_documents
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
