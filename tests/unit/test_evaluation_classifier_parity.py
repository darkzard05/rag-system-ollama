"""Evaluation helpers must not fork production query/reference classifiers."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from scripts.evaluation.eval_quality import _is_general_intent
from scripts.evaluation.repro_reference_citations import is_reference_like

from common.constants import is_reference_section
from common.query_signals import is_greeting_only

_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "query",
    [
        "which?",
        "누구나",
        "hi CM3?",
        "hello there",
        "안녕하세요! 반가워요! 오랜만이에요!",
        "안녕하세요!",
    ],
)
def test_eval_intent_matches_the_production_classifier(query: str) -> None:
    assert _is_general_intent(query) is is_greeting_only(query.strip())


@pytest.mark.parametrize(
    "section",
    [
        "Reference Frame Transformation",
        "참고문헌",
        "References ... 14",
        "12. Bibliography",
        "2 RESULTS",
    ],
)
def test_reference_repro_matches_the_production_classifier(section: str) -> None:
    summary = {"section": section, "is_reference": False}
    assert is_reference_like(summary) is is_reference_section(section)


def _top_function(path: Path, name: str) -> ast.FunctionDef:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )


def _calls(fn: ast.FunctionDef, name: str) -> bool:
    return any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == name
        for node in ast.walk(fn)
    )


def test_evaluation_intent_is_a_thin_shared_classifier_wrapper() -> None:
    fn = _top_function(
        _ROOT / "scripts" / "evaluation" / "eval_quality.py", "_is_general_intent"
    )
    assert _calls(fn, "is_greeting_only"), (
        "Use common.query_signals.is_greeting_only instead of copying intent rules"
    )
    assert not _calls(fn, "len")
    assert not _calls(fn, "any")


def test_reference_repro_is_a_thin_shared_classifier_wrapper() -> None:
    fn = _top_function(
        _ROOT / "scripts" / "evaluation" / "repro_reference_citations.py",
        "is_reference_like",
    )
    assert _calls(fn, "is_reference_section"), (
        "Use common.constants.is_reference_section instead of a substring regex"
    )
    assert not any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "re"
        for node in ast.walk(fn)
    ), "Do not reintroduce a reference-section regex in the repro script"
