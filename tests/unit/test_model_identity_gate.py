"""Session-selected model identity must never fall back to the default.

The same incomplete-model-identity mistake recurred at three boundaries:

- post-build preload warmed the hardcoded default instead of the
  session-selected model (``7d0ac2f``);
- unnamed cached llm/embedder objects skipped model-switch detection
  (``e6620a5``);
- grade passed ``DEFAULT_OLLAMA_MODEL`` instead of the config llm identity to
  ``_safe_invoke`` (``fe2019c``).

All identity extraction now goes through ``core.model_identity.model_identity``
(including unwrapping bind()/delegate wrappers). This gate rejects local
``getattr(..., "model"/"model_name")`` extraction, loops over the two identity
attrs, direct default-model arguments to ``_safe_invoke``, and argument-less
preload scheduling, and pins the real pre-fix revisions.
"""

from __future__ import annotations

import ast
import pathlib
import subprocess
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from core.graph._graph_core import _safe_invoke
from core.model_identity import model_identity

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SRC_ROOT = _ROOT / "src"
_HELPER = pathlib.Path("src/core/model_identity.py")
_IDENTITY_ATTRS = {"model", "model_name"}


def _identity_getattr_violations(source: str) -> list[str]:
    problems: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not (isinstance(func, ast.Name) and func.id == "getattr"):
            continue
        if len(node.args) < 2:
            continue
        attr = node.args[1]
        if (
            isinstance(attr, ast.Constant)
            and isinstance(attr.value, str)
            and attr.value in _IDENTITY_ATTRS
        ):
            problems.append(
                f"line {node.lineno}: getattr(..., {attr.value!r}) identity lookup"
            )
    return problems


def _identity_attr_loop_violations(source: str) -> list[str]:
    problems: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.For):
            continue
        values: list[str] = []
        if isinstance(node.iter, (ast.Tuple, ast.List)):
            for elt in node.iter.elts:
                if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                    values.append(elt.value)
        if _IDENTITY_ATTRS.issubset(values):
            problems.append(f"line {node.lineno}: loops over ('model', 'model_name')")
    return problems


def _default_model_call_violations(source: str) -> list[str]:
    problems: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = ""
        if isinstance(func, ast.Name):
            name = func.id
        elif isinstance(func, ast.Attribute):
            name = func.attr
        if name == "_safe_invoke":
            for keyword in node.keywords:
                if keyword.arg != "model_name":
                    continue
                value = keyword.value
                is_default_model = (
                    isinstance(value, ast.Name) and value.id == "DEFAULT_OLLAMA_MODEL"
                ) or (
                    isinstance(value, ast.Attribute)
                    and value.attr == "DEFAULT_OLLAMA_MODEL"
                )
                if is_default_model:
                    problems.append(
                        f"line {node.lineno}: _safe_invoke(model_name=DEFAULT...)"
                    )
        if name == "_schedule_model_preload" and not node.args and not node.keywords:
            problems.append(f"line {node.lineno}: preload scheduled without model")
    return problems


def _git_show(spec: str) -> str:
    return subprocess.check_output(
        ["git", "show", spec], cwd=_ROOT, text=True, encoding="utf-8"
    )


def test_model_identity_extraction_has_one_owner() -> None:
    problems: list[str] = []
    for path in sorted(_SRC_ROOT.rglob("*.py")):
        rel = path.relative_to(_ROOT).as_posix()
        if rel == _HELPER.as_posix():
            continue
        source = path.read_text(encoding="utf-8")
        for problem in _identity_getattr_violations(source):
            problems.append(f"{rel}: {problem}")
        for problem in _identity_attr_loop_violations(source):
            problems.append(f"{rel}: {problem}")
        for problem in _default_model_call_violations(source):
            problems.append(f"{rel}: {problem}")
    assert not problems, (
        "Use core.model_identity.model_identity and pass the session/config "
        f"model instead of DEFAULT_OLLAMA_MODEL: {problems}"
    )


def test_model_identity_prefers_model_then_model_name() -> None:
    assert model_identity(SimpleNamespace(model="m1", model_name="m2")) == "m1"
    assert model_identity(SimpleNamespace(model=None, model_name="m2")) == "m2"
    assert model_identity(SimpleNamespace(model="", model_name="m2")) == "m2"
    assert model_identity(SimpleNamespace(model=None, model_name=None)) == ""


def test_model_identity_unwraps_bound_and_delegate_wrappers() -> None:
    named = SimpleNamespace(model="session-model:7b", model_name=None)
    bound = SimpleNamespace(bound=named)
    inner = SimpleNamespace(_inner=bound)
    delegate = SimpleNamespace(_delegate=inner)
    assert model_identity(bound) == "session-model:7b"
    assert model_identity(inner) == "session-model:7b"
    assert model_identity(delegate) == "session-model:7b"


def test_model_identity_missing_and_mock_are_bounded() -> None:
    assert model_identity(None) == ""
    assert model_identity(object()) == ""
    # MagicMock invents attributes on every access; unwrapping must terminate.
    assert model_identity(MagicMock()) == ""


def test_model_identity_cycle_terminates() -> None:
    first = SimpleNamespace()
    second = SimpleNamespace(bound=first)
    first.bound = second
    assert model_identity(first) == ""


class _UseLLM:
    def __init__(self, seen: list[str], model_name: str) -> None:
        seen.append(model_name)

    async def __aenter__(self) -> None:
        return None

    async def __aexit__(self, *args: object) -> bool:
        return False


class _Coordinator:
    def __init__(self, seen: list[str]) -> None:
        self.seen = seen

    def use_llm(self, *, model_name: str) -> _UseLLM:
        return _UseLLM(self.seen, model_name)


@pytest.mark.asyncio
async def test_safe_invoke_pins_wrapped_model_over_default(monkeypatch) -> None:
    seen: list[str] = []
    coordinator = _Coordinator(seen)

    class _Binding:
        bound = SimpleNamespace(model="wrapped-model:7b")

        async def ainvoke(self, prompt: str, config: dict[str, Any]) -> Any:
            return SimpleNamespace(content="ok")

    monkeypatch.setattr(
        "core.resource_manager.get_resource_manager", lambda: coordinator
    )
    result = await _safe_invoke(_Binding(), "prompt", {})
    assert result.content == "ok"
    assert seen == ["wrapped-model:7b"]


def test_gate_rejects_real_pre_fix_model_identity_mistakes() -> None:
    old_grade = _git_show("fe2019c^:src/core/graph/_grade_verify.py")
    old_reranker = _git_show("7f0b86a:src/core/async_reranker.py")
    old_pipeline = _git_show("7d0ac2f^:src/core/pipeline_builder.py")

    assert any(
        "getattr" in problem for problem in _identity_getattr_violations(old_grade)
    ), _identity_getattr_violations(old_grade)
    assert any(
        "model_name" in problem for problem in _default_model_call_violations(old_grade)
    ), _default_model_call_violations(old_grade)
    assert any(
        "loops over" in problem
        for problem in _identity_attr_loop_violations(old_reranker)
    ), _identity_attr_loop_violations(old_reranker)
    assert any(
        "preload scheduled without model" in problem
        for problem in _default_model_call_violations(old_pipeline)
    ), _default_model_call_violations(old_pipeline)
