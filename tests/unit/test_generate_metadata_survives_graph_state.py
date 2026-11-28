"""Generate metadata must survive the LangGraph state boundary."""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from api.schemas import GraphState

_METADATA = {
    "confidence": 0.93,
    "prompt_version": "2.0",
    "parse_failed": False,
    "echo_detected": False,
    "over_budget": False,
    "regenerated": "short-answer",
}


def test_graph_state_has_generate_metadata_channels() -> None:
    for key in _METADATA:
        assert key in GraphState.__annotations__


def test_langgraph_keeps_generate_metadata_channels() -> None:
    def fake_node(_state: GraphState) -> dict:
        return {"response": "answer", **_METADATA}

    workflow = StateGraph(GraphState)
    workflow.add_node("fake", fake_node)
    workflow.add_edge(START, "fake")
    workflow.add_edge("fake", END)

    result = workflow.compile().invoke(
        {
            "input": "q",
            "intent": "general",
            "route": "generate",
            "search_queries": [],
            "relevant_docs": [],
            "response": None,
            "thought": None,
            "context": None,
            "context_fingerprint": None,
            "performance": None,
            "search_weights": None,
            "query_embedding": None,
            "is_cached": False,
            "cached_response": None,
            "cached_citations": None,
            "citations": None,
            "short_query": False,
            "retry_count": 0,
            "verification_route": None,
            "verification_issues": None,
            "regeneration_count": 0,
        }
    )

    for key, value in _METADATA.items():
        assert result[key] == value
