"""Pin the grade memo key to the full identity of what grading depends on.

Three fixes on the same day each widened the key after a stale reuse bug:

- ``2dcba3a``: ordered doc ids replaced the sorted set (grade prompt order
  affects the top-document choice);
- ``47cd3d0``: added the grading LLM identity and document content (same
  ``doc_id`` could carry different text; different models judge differently);
- ``859b9d0``: keyed on the original question, not the rewritten search query
  (two originals whose rewrites converge must not share a verdict).

Each fix shipped without a gate pinning the key components. This module pins
the observable key distinctions, rejects a key that drops any component or
reintroduces the rewrite query, and proves the detectors reject the real
pre-fix revisions (``2dcba3a^``, ``47cd3d0^``, ``859b9d0^``). It runs
locally and in CI through ``pytest tests/unit``.
"""

from __future__ import annotations

import ast
import pathlib
import subprocess
from types import SimpleNamespace

from langchain_core.documents import Document

from core.graph._grade_verify import (
    _grade_memo_key,
    _grade_model_identity,
)

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SRC_ROOT = _ROOT / "src"
_GRADE_VERIFY = _SRC_ROOT / "core" / "graph" / "_grade_verify.py"


def _git_show(spec: str) -> str:
    return subprocess.check_output(
        ["git", "show", spec], cwd=_ROOT, text=True, encoding="utf-8"
    )


def _find_function(
    tree: ast.AST, name: str
) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
    for node in ast.walk(tree):
        if (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == name
        ):
            return node
    return None


def _grade_memo_key_problems(source: str) -> list[str]:
    """Reject a grade memo key that omits identity or reads the rewrite."""
    tree = ast.parse(source)
    fn = _find_function(tree, "_grade_memo_key")
    if fn is None:
        return ["_grade_memo_key missing"]

    problems: list[str] = []
    for node in ast.walk(fn):
        if isinstance(node, ast.Name) and node.id == "search_queries":
            problems.append(
                "_grade_memo_key reads search_queries (the rewrite) instead of "
                "the original state input"
            )
            break
        if isinstance(node, ast.Constant) and node.value == "search_queries":
            problems.append(
                "_grade_memo_key reads search_queries (the rewrite) instead of "
                "the original state input"
            )
            break

    input_reads = [
        node
        for node in ast.walk(fn)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "get_state_attr"
        and len(node.args) >= 2
        and isinstance(node.args[1], ast.Constant)
        and node.args[1].value == "input"
    ]
    if not input_reads:
        problems.append("_grade_memo_key must key on the original state input")

    returns = [node for node in ast.walk(fn) if isinstance(node, ast.Return)]
    if not returns:
        problems.append("_grade_memo_key has no return")
    else:
        ret_names = {
            node.id for node in ast.walk(returns[-1]) if isinstance(node, ast.Name)
        }
        if "model" not in ret_names:
            problems.append("_grade_memo_key return omits the model identity")
        if "query" not in ret_names:
            problems.append("_grade_memo_key return omits the query")

    for node in ast.walk(fn):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in {"sorted", "set"}
        ):
            problems.append(f"_grade_memo_key orders/merges docs via {node.func.id}()")

    # Content inclusion counts via the raw read shapes OR delegation to the
    # single extraction owner (common.doc_fields.doc_page_text); the observable
    # contract is pinned behaviorally by the changed-content test below.
    has_content = any(
        (isinstance(node, ast.Constant) and node.value == "page_content")
        or (isinstance(node, ast.Attribute) and node.attr == "page_content")
        or (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "doc_page_text"
        )
        for node in ast.walk(fn)
    )
    if not has_content:
        problems.append(
            "_grade_memo_key omits document content (page_content; same "
            "doc_id can carry changed text)"
        )

    fast_hash_calls = [
        node
        for node in ast.walk(fn)
        if isinstance(node, ast.Call)
        and (
            (isinstance(node.func, ast.Name) and node.func.id == "fast_hash")
            or (isinstance(node.func, ast.Attribute) and node.func.attr == "fast_hash")
        )
    ]
    if len(fast_hash_calls) < 2:
        problems.append(
            "_grade_memo_key must hash per-document content and the final key"
        )

    if not any(
        isinstance(node, ast.Name) and node.id == "_doc_stable_id"
        for node in ast.walk(fn)
    ):
        problems.append("_grade_memo_key omits _doc_stable_id")

    return problems


def _model_threading_problems(source: str) -> list[str]:
    """Reject calls that build/store the memo key without the model identity."""
    tree = ast.parse(source)
    problems: list[str] = []
    identity_fn = _find_function(tree, "_grade_model_identity")
    if identity_fn is None:
        problems.append("_grade_model_identity missing")
    elif not any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "model_identity"
        for node in ast.walk(identity_fn)
    ):
        problems.append(
            "_grade_model_identity must delegate to core.model_identity.model_identity"
        )

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            continue
        if node.func.id == "_grade_memo_key":
            has_model = len(node.args) >= 3 or any(
                kw.arg == "model" for kw in node.keywords
            )
            if not has_model:
                problems.append(
                    f"line {node.lineno}: _grade_memo_key called without the "
                    "grading model identity"
                )
        elif node.func.id == "_store_grade_memo":
            has_model = len(node.args) >= 5 or any(
                kw.arg == "model" for kw in node.keywords
            )
            if not has_model:
                problems.append(
                    f"line {node.lineno}: _store_grade_memo called without the "
                    "grading model identity"
                )
    return problems


def test_grade_memo_key_carries_full_identity() -> None:
    source = _GRADE_VERIFY.read_text(encoding="utf-8")
    problems = _grade_memo_key_problems(source)
    problems.extend(_model_threading_problems(source))
    assert not problems, (
        "Grade memo key must include the original question, the grading model "
        "identity, and ordered (doc_id, content hash) pairs, and every key/store "
        f"call must thread the model identity: {problems}"
    )


def test_gate_rejects_real_pre_fix_grade_memo_keys() -> None:
    unkeyed = _git_show("2dcba3a^:src/core/graph/_grade_verify.py")
    no_content_model = _git_show("47cd3d0^:src/core/graph/_grade_verify.py")
    rewrite_keyed = _git_show("859b9d0^:src/core/graph/_grade_verify.py")

    unkeyed_problems = _grade_memo_key_problems(unkeyed)
    assert any("sorted()" in p for p in unkeyed_problems), unkeyed_problems
    assert any("page_content" in p for p in unkeyed_problems), unkeyed_problems
    assert any("model identity" in p for p in unkeyed_problems), unkeyed_problems
    assert any(
        "without the grading model identity" in p
        for p in _model_threading_problems(unkeyed)
    )

    content_problems = _grade_memo_key_problems(no_content_model)
    assert any("page_content" in p for p in content_problems), content_problems
    assert any("model identity" in p for p in content_problems), content_problems

    rewrite_problems = _grade_memo_key_problems(rewrite_keyed)
    assert any("search_queries" in p for p in rewrite_problems), rewrite_problems


def _doc(doc_id: str, content: str) -> Document:
    return Document(page_content=content, metadata={"doc_id": doc_id})


def _state(query: str, rewritten: str | None = None) -> dict:
    state: dict = {"input": query}
    if rewritten is not None:
        state["search_queries"] = [rewritten]
    return state


def test_grade_memo_key_distinguishes_model_identity() -> None:
    docs = [_doc("d1", "content one")]
    state = _state("question")
    key_a = _grade_memo_key(state, docs, "model-a")
    key_b = _grade_memo_key(state, docs, "model-b")
    assert key_a != key_b
    assert key_a != _grade_memo_key(state, docs, "")


def test_grade_memo_key_uses_config_llm_identity() -> None:
    docs = [_doc("d1", "content one")]
    state = _state("question")
    cfg_a = {"configurable": {"llm": SimpleNamespace(model="llama-a")}}
    cfg_b = {"configurable": {"llm": SimpleNamespace(model_name="llama-b")}}
    key_a = _grade_memo_key(state, docs, _grade_model_identity(cfg_a))
    key_b = _grade_memo_key(state, docs, _grade_model_identity(cfg_b))
    assert key_a != key_b


def test_grade_memo_key_preserves_document_order() -> None:
    first = _doc("d1", "alpha")
    second = _doc("d2", "beta")
    state = _state("question")
    assert _grade_memo_key(state, [first, second], "m") != _grade_memo_key(
        state, [second, first], "m"
    )


def test_grade_memo_key_distinguishes_changed_content_for_same_doc_id() -> None:
    state = _state("question")
    original = _grade_memo_key(state, [_doc("d1", "old text")], "m")
    changed = _grade_memo_key(state, [_doc("d1", "new text")], "m")
    assert original != changed


def test_grade_memo_key_uses_original_question_not_rewrite() -> None:
    docs = [_doc("d1", "content")]
    key_one = _grade_memo_key(_state("original A", "shared rewrite"), docs, "m")
    key_two = _grade_memo_key(_state("original A", "other rewrite"), docs, "m")
    key_other = _grade_memo_key(_state("original B", "shared rewrite"), docs, "m")
    assert key_one == key_two
    assert key_one != key_other
