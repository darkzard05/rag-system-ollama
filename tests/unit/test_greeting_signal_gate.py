"""Pin greeting-only routing to one classifier and its past failures.

Inline substring/boundary/remainder decisions were corrected in ``65a415c``,
``d6a5352``, ``0743f8f``, ``47e0048``, and ``b7d9930`` without durable behavior
coverage. The pure classifier now owns that decision; this module pins the
observable cases and rejects another inline implementation in ``preprocess``.
It runs locally and in CI through ``pytest tests/unit``.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from common.query_signals import is_greeting_only

_RETRIEVAL_SOURCE = (
    Path(__file__).resolve().parents[2] / "src" / "core" / "graph" / "_retrieval.py"
)


@pytest.mark.parametrize(
    "query",
    [
        "안녕",
        "안녕하세요!",
        "안녕하십니까",
        "안녕하십니까?",
        "반가워요",
        "누구세요?",
        "hi",
        "Hello!",
        "hello there",
        "HI THERE!",
        "hello, there",
        "hello there, hello there!",
        "안녕하세요! 반가워요!",
        "안녕하세요! 반가워요! 오랜만이에요!",
    ],
)
def test_pure_greetings_route_to_general_chat(query: str) -> None:
    assert is_greeting_only(query) is True


@pytest.mark.parametrize(
    "query",
    [
        "",
        "which?",
        "this?",
        "누구나",
        "반가워하는",
        "hi-there",
        "hello-world",
        "hi CM3?",
        "안녕 CM3?",
        "저자는 누구야?",
        "안녕, 너는 누구야?",
        "안녕하세요! 저는 문서 분석을 돕는 AI 어시스턴트입니다.",
        "안녕하십니까 CM3?",
        "hello мир, как дела?",
    ],
)
def test_questions_and_word_internal_matches_stay_rag_queries(query: str) -> None:
    assert is_greeting_only(query) is False


def _preprocess_function(
    source: str,
) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
    tree = ast.parse(source)
    return next(
        (
            node
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == "preprocess"
        ),
        None,
    )


def _inline_greeting_problems(source: str) -> list[str]:
    fn = _preprocess_function(source)
    if fn is None:
        return ["preprocess: missing"]

    problems: list[str] = []
    calls = [node for node in ast.walk(fn) if isinstance(node, ast.Call)]
    if not any(
        isinstance(call.func, ast.Name) and call.func.id == "is_greeting_only"
        for call in calls
    ):
        problems.append("does not call common.query_signals.is_greeting_only")

    for call in calls:
        if (
            isinstance(call.func, ast.Attribute)
            and isinstance(call.func.value, ast.Name)
            and call.func.value.id == "re"
            and call.func.attr in {"search", "sub"}
        ):
            problems.append(f"reimplements greeting parsing with re.{call.func.attr}")
    for node in ast.walk(fn):
        if isinstance(node, ast.Name) and node.id.startswith(
            ("_greet", "_is_greeting_only")
        ):
            problems.append(f"reintroduces inline classifier state {node.id}")
    return sorted(set(problems))


def test_preprocess_delegates_the_greeting_decision() -> None:
    problems = _inline_greeting_problems(_RETRIEVAL_SOURCE.read_text(encoding="utf-8"))
    assert not problems, (
        "Greeting detection belongs to common.query_signals.is_greeting_only; "
        f"do not rebuild it in preprocess: {problems}"
    )


@pytest.mark.parametrize(
    "old_source",
    [
        """\
async def preprocess(state, config, *, writer):
    query = state["input"].strip()
    intent = "rag"
    if len(query) < 10 and any(
        g in query.lower() for g in ["안녕", "hi", "hello", "반가워", "누구"]
    ):
        intent = "general"
""",
        """\
async def preprocess(state, config, *, writer):
    query = state["input"].strip()
    intent = "rag"
    _greet_ko = r"(?:안녕(?:하세요|합니다|해요|야|요|$|\\s))"
    _greet_match = re.search(_greet_ko, query) or re.search(
        r"\\b(?:hi|hello)(?![\\w-])", query.lower()
    )
    _is_greeting_only = False
    if _greet_match is not None:
        _rest = re.sub(_greet_ko, " ", query)
        _is_greeting_only = not re.search(r"[A-Za-z0-9]", _rest)
    if len(query) < 10 and _is_greeting_only:
        intent = "general"
""",
    ],
    ids=["substring-and-length-gate", "single-removal-and-length-gate"],
)
def test_gate_rejects_real_pre_fix_classifier_shapes(old_source: str) -> None:
    assert _inline_greeting_problems(old_source)
