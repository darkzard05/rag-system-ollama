"""Malformed scores/confidences are coerced by exactly one owner.

The same class shipped repeatedly: ``float(d.metadata.get("rerank_score",
0.0))`` sort keys and ``float(raw_score)`` retriever reads raise on
None/strings and let NaN through — NaN comparisons are always False, so
threshold checks and rankings silently misbehave. ``d9fe0ea`` routed the
rerank_score sites through a private ``_safe_score`` and ``e20daaa`` fixed
the retriever read one commit later, but the owner lived inside the graph
package, so hand-rolled coercions survived outside it: ``rag_core`` recorded
``float(result.get("confidence", 0.0) or 0.0)`` (NaN reaches the QA trace
JSONL, a string confidence crashes the turn after the answer is produced),
and the UI status line dropped string scores while rendering ``nan``.

``common.ranking.safe_score`` is now the single owner (None/invalid/NaN →
0.0). This gate rejects, across ``src/``:

1. ``float(...)`` over a score-key ``.get`` — directly or through a local
   name assigned from one (``raw = meta.get("score")`` + ``float(raw)``),
2. a raw score-key ``.get`` stored under ANY score key (``score``,
   ``rerank_score``, ``confidence``, ``aggregated_score``) without passing
   through ``safe_score`` — the store-key list was widened from
   ``score``/``confidence`` to every score key the gate knows: the same
   raw-store mistake hides under the adjacent key names (a ``"rerank_score"``
   or ``"aggregated_score"`` store is the same missing coercion), and the
   widened scan finds zero current violations,
3. a second ``safe_score``/``_safe_score`` definition outside the owner.

Producers that convert their own freshly computed values
(``float(passage["score"])`` from FlashRank, ``float(scores[idx])`` from
bm25s) are not flagged: they read subscripts/iterators, not metadata
lookups. Behavior pins cover the owner corpus plus every boundary that once
leaked (QA-turn recording, UI top scores, citation enrichment).
"""

from __future__ import annotations

import ast
import math
import pathlib
import subprocess
import textwrap
from contextlib import ExitStack
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.documents import Document

from common.ranking import safe_score

_SRC_ROOT = pathlib.Path(__file__).resolve().parents[2] / "src"
_ROOT = pathlib.Path(__file__).resolve().parents[2]
_OWNER = pathlib.Path("common/ranking.py")
_OWNER_NAME = "safe_score"
_SCORE_KEYS = frozenset({"score", "rerank_score", "confidence", "aggregated_score"})
# Every score key is also a store key: a raw score lookup stored under any of
# them without the owner is the same missing coercion, whatever it is named.
_STORE_KEYS = _SCORE_KEYS


def _is_score_get(node: ast.AST) -> bool:
    """``X.get("<score key>"...)`` — an untrusted metadata/payload lookup."""
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "get"
        and bool(node.args)
        and isinstance(node.args[0], ast.Constant)
        and node.args[0].value in _SCORE_KEYS
    )


def _is_float_call(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "float"
    )


def _is_owner_call(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == _OWNER_NAME
    )


def _contains(node: ast.AST, predicate: Any) -> bool:
    return any(predicate(n) for n in ast.walk(node))


def _has_uncoerced_score_get(node: ast.AST) -> bool:
    """True when a score-key ``.get`` sits outside any ``safe_score(...)`` call."""
    if _is_owner_call(node):
        return False  # gets inside the owner call are coerced
    if _is_score_get(node):
        return True
    return any(_has_uncoerced_score_get(child) for child in ast.iter_child_nodes(node))


def _score_violations(source: str) -> list[str]:
    """Return one message per raw score coercion in ``source``."""
    problems: list[str] = []
    tainted: set[str] = set()

    def scan(node: ast.AST) -> None:
        if isinstance(node, ast.NamedExpr):
            if (
                node.value is not None
                and _contains(node.value, _is_score_get)
                and isinstance(node.target, ast.Name)
            ):
                tainted.add(node.target.id)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            value = getattr(node, "value", None)
            if value is not None and _contains(value, _is_score_get):
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Name) and isinstance(
                        getattr(sub, "ctx", None), ast.Store
                    ):
                        tainted.add(sub.id)
        elif _is_float_call(node):
            for arg in node.args:
                if _contains(arg, _is_score_get) or (
                    isinstance(arg, ast.Name) and arg.id in tainted
                ):
                    problems.append(
                        f"line {node.lineno}: float() over a score/confidence lookup"
                    )
        if isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values, strict=False):
                if (
                    isinstance(key, ast.Constant)
                    and key.value in _STORE_KEYS
                    and value is not None
                    and _has_uncoerced_score_get(value)
                ):
                    problems.append(
                        f"line {node.lineno}: raw score/confidence stored "
                        f"under {key.value!r} without safe_score"
                    )
        for child in ast.iter_child_nodes(node):
            scan(child)

    scan(ast.parse(source))
    return problems


def test_no_raw_score_coercion_outside_the_owner() -> None:
    problems: list[str] = []
    for path in _SRC_ROOT.rglob("*.py"):
        rel = path.relative_to(_SRC_ROOT)
        if rel.as_posix() == _OWNER.as_posix():
            continue
        for problem in _score_violations(path.read_text(encoding="utf-8")):
            problems.append(f"{rel.as_posix()}: {problem}")
    assert not problems, (
        "Use common.ranking.safe_score(raw) instead of a hand-rolled float()/raw "
        "store of score, rerank_score, confidence, or aggregated_score lookups — "
        f"float() raises on None/strings and lets NaN through: {problems}"
    )


def test_safe_score_is_defined_only_in_the_owner() -> None:
    definitions: list[tuple[str, str]] = []
    for path in _SRC_ROOT.rglob("*.py"):
        rel = path.relative_to(_SRC_ROOT)
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(
                node, ast.FunctionDef | ast.AsyncFunctionDef
            ) and node.name in {"safe_score", "_safe_score"}:
                definitions.append((rel.as_posix(), node.name))
    assert definitions == [(_OWNER.as_posix(), _OWNER_NAME)]


# ---------------------------------------------------------------------------
# Owner behavior
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, 0.0),
        (float("nan"), 0.0),
        ("abc", 0.0),
        ([1, 2], 0.0),
        ({"a": 1}, 0.0),
        ("0.7", 0.7),
        (0.5, 0.5),
        (1, 1.0),
        (True, 1.0),
        (-0.25, -0.25),
    ],
)
def test_safe_score_corpus(raw: Any, expected: float) -> None:
    assert safe_score(raw) == expected


def test_safe_score_passes_infinity_through() -> None:
    # inf is a valid float; confidence ranges are clamped by AnswerStructure
    # (ge=0, le=1) and the query-cache writer, not by the score coercion.
    assert safe_score(float("inf")) == float("inf")


# ---------------------------------------------------------------------------
# Boundary behavior pins (each site leaked before this change)
# ---------------------------------------------------------------------------


def _aquery_harness(rag: Any, confidence: Any) -> tuple[Any, Any]:
    engine = MagicMock()
    engine.ainvoke = AsyncMock(
        return_value={
            "response": "답변입니다",
            "relevant_docs": [],
            "performance": {},
            "is_cached": False,
            "citations": [],
            "confidence": confidence,
        }
    )
    session_manager = MagicMock()
    session_manager.get.return_value = None
    return engine, session_manager


@pytest.mark.asyncio
@pytest.mark.parametrize("raw_conf", [float("nan"), "abc", None])
async def test_aquery_qa_turn_confidence_goes_through_the_owner(
    raw_conf: Any,
) -> None:
    from core.rag_core import RAGSystem

    rag = RAGSystem(session_id="safe-score-query")
    engine, session_manager = _aquery_harness(rag, raw_conf)

    with ExitStack() as stack:
        stack.enter_context(patch("core.rag_core.SessionManager", session_manager))
        stack.enter_context(
            patch(
                "core.rag_core.prepare_query_config_or_build",
                AsyncMock(return_value={}),
            )
        )
        stack.enter_context(
            patch.object(rag, "_get_rag_engine", AsyncMock(return_value=engine))
        )
        stack.enter_context(patch("core.rag_core.hydrate_documents", AsyncMock()))
        stack.enter_context(
            patch("core.rag_core.get_resource_manager", return_value=MagicMock())
        )
        stack.enter_context(
            patch(
                "services.monitoring.performance_monitor.get_performance_monitor",
                return_value=MagicMock(),
            )
        )
        stack.enter_context(
            patch("services.monitoring.performance_monitor.OperationType", MagicMock())
        )
        stack.enter_context(
            patch("core.graph.graph_builder.format_context", return_value="ctx")
        )
        record_mock = stack.enter_context(patch("core.rag_core.record_qa_turn"))
        await rag.aquery("질문")

    recorded = record_mock.call_args.kwargs["confidence"]
    assert math.isfinite(recorded), f"NaN confidence reached the QA trace: {recorded}"
    assert recorded == 0.0


def _astream_events_with_confidence(confidence: Any) -> list[dict[str, Any]]:
    return [
        {
            "event": "on_chain_stream",
            "metadata": {},
            "data": {"chunk": {"preprocess": {"intent": "rag", "is_cached": False}}},
        },
        {
            "event": "on_chain_stream",
            "metadata": {},
            "data": {
                "chunk": {
                    "generate": {
                        "response": "최종",
                        "citations": [],
                        "confidence": confidence,
                        "prompt_version": "v1",
                        "regenerated": "",
                        "parse_failed": False,
                        "echo_detected": False,
                        "over_budget": False,
                        "performance": {},
                    }
                }
            },
        },
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("raw_conf", [float("nan"), "abc"])
async def test_astream_qa_turn_confidence_goes_through_the_owner(
    raw_conf: Any,
) -> None:
    from core.rag_core import RAGSystem

    rag = RAGSystem(session_id="safe-score-stream")
    breaker = MagicMock()
    registry = MagicMock()
    registry.get_breaker.return_value = breaker
    session_manager = MagicMock()
    session_manager.get.return_value = None
    events = _astream_events_with_confidence(raw_conf)

    async def fake_stream(*args: Any, **kwargs: Any):
        for event in events:
            yield event

    breaker.call_async_stream = fake_stream

    with ExitStack() as stack:
        stack.enter_context(patch("core.rag_core.SessionManager", session_manager))
        stack.enter_context(
            patch(
                "core.rag_core.prepare_query_config_or_build",
                AsyncMock(return_value={}),
            )
        )
        stack.enter_context(
            patch.object(rag, "_get_rag_engine", AsyncMock(return_value=MagicMock()))
        )
        stack.enter_context(
            patch("core.rag_core.get_circuit_breaker_registry", return_value=registry)
        )
        stack.enter_context(
            patch("core.rag_core.get_resource_manager", return_value=MagicMock())
        )
        stack.enter_context(patch("core.rag_core.hydrate_documents", AsyncMock()))
        record_mock = stack.enter_context(patch("core.rag_core.record_qa_turn"))
        gen = await rag.astream("질문")
        while True:
            try:
                await anext(gen)
            except StopAsyncIteration:
                break

    recorded = record_mock.call_args.kwargs["confidence"]
    assert math.isfinite(recorded), f"NaN confidence reached the QA trace: {recorded}"
    assert recorded == 0.0


def test_build_process_top_scores_use_the_owner() -> None:
    from ui.components.streaming_core import _build_process

    msg = {
        "process_steps": [],
        "documents": [
            {"metadata": {"current_section": "A", "rerank_score": float("nan")}},
            {"metadata": {"current_section": "B", "rerank_score": "0.7"}},
            {"metadata": {"current_section": "C"}},  # absent -> skipped
            {"metadata": {"current_section": "D", "rerank_score": None}},  # None
        ],
    }

    proc = _build_process(msg)

    assert {s["section"]: s["score"] for s in proc["top_scores"]} == {
        "A": 0.0,
        "B": 0.7,
    }


def test_enrich_citations_coerces_malformed_scores() -> None:
    from core.graph._generate import _enrich_citations

    docs = [
        Document(
            page_content="alpha beta gamma",
            metadata={"doc_id": "d1", "rerank_score": "n/a"},
        ),
        Document(
            page_content="delta epsilon", metadata={"doc_id": "d2", "rerank_score": 0.4}
        ),
    ]

    items = _enrich_citations(
        [{"doc_id": "d1", "anchor": "alpha"}, {"doc_id": "d2", "anchor": "delta"}],
        docs,
    )

    assert [item["score"] for item in items] == [0.0, 0.4]


# ---------------------------------------------------------------------------
# Proofs against real past mistakes
# ---------------------------------------------------------------------------


def _git_show(rev: str, path: str) -> str:
    return subprocess.check_output(
        ["git", "show", f"{rev}:{path}"], cwd=_ROOT, text=True, encoding="utf-8"
    )


def test_gate_rejects_the_pre_fix_graph_sources() -> None:
    """d9fe0ea fixed float(rerank_score) sites; the detector must flag them."""
    old_generate = _git_show("d9fe0ea^", "src/core/graph/_generate.py")
    old_retrieval = _git_show("d9fe0ea^", "src/core/graph/_retrieval.py")
    assert len(_score_violations(old_generate)) >= 2
    assert len(_score_violations(old_retrieval)) >= 1


def test_gate_rejects_the_pre_fix_retriever_read() -> None:
    """e20daaa fixed raw_score = metadata.get('score') + float(raw_score)."""
    old_retrieval = _git_show("e20daaa^", "src/core/graph/_retrieval.py")
    assert len(_score_violations(old_retrieval)) >= 1


def test_gate_rejects_the_surviving_hand_rolled_shapes() -> None:
    """The rag_core/UI/cache-write shapes that outlived the graph fixes."""
    old_qa_confidence = 'confidence=float(result.get("confidence", 0.0) or 0.0)'
    assert _score_violations(old_qa_confidence)

    old_ui_walrus = textwrap.dedent(
        """
        if (score := meta.get("rerank_score")) is None:
            continue
        with contextlib.suppress(TypeError, ValueError):
            top_scores.append(
                {
                    "section": meta.get("current_section", ""),
                    "score": round(float(score), 3),
                }
            )
        """
    )
    assert _score_violations(old_ui_walrus)

    old_citation_store = '"score": meta.get("rerank_score", meta.get("score", 0.0)),'
    assert _score_violations(f"item = {{{old_citation_store}}}")

    old_cache_store = '_cache_kwargs = {"confidence": result.get("confidence", 0.0)}'
    assert _score_violations(old_cache_store)


def test_widened_store_keys_reject_adjacent_key_shapes() -> None:
    """The raw-store class also hides under rerank_score/aggregated_score keys."""
    old_rerank_store = 'item = {"rerank_score": meta.get("rerank_score", 0.0)}'
    assert _score_violations(old_rerank_store), old_rerank_store
    old_agg_store = 'out = {"aggregated_score": result.get("aggregated_score")}'
    assert _score_violations(old_agg_store), old_agg_store
    # Control: the same values stored under a non-score key are not stores of
    # record-score payloads and stay unflagged (no over-broad taint).
    assert _score_violations('note = {"label": meta.get("rerank_score", 0.0)}') == []
