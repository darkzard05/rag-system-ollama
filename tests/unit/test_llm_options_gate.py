"""Keep ChatOllama ``options`` assembly in one owner.

The same num_ctx-omission bug shipped three times: the warmup bind
(``54db889``), the grade bind (``edced0c``), and the query-condensation bind
(``40d418a``). ``ChatOllama._chat_params`` sends ONLY the bound ``options``
dict — instance fields are not merged — so a hand-rolled dict that forgets
``num_ctx`` asks Ollama for its default context, tears down the prewarmed
runner, and pays a multi-second model reload on the next grade/generate call.

All options dicts now come from ``core._loaders.generation_options`` through
``core._loaders.bind_inference``. This gate fails any ``options=`` keyword
argument on any call, any ``dict(num_ctx=...)``/``dict(options=...)``
constructor, any ``["options"] = <value>`` store (any right-hand side), or any
dict literal keyed ``num_ctx``/``num_predict``/``options`` in ``src/`` outside
that owner.

The scan was widened from the four originally shipped shapes after an audit
found the bypasses an agent could take around a Dict-only check: the
``dict(...)`` constructor form, an ``["options"] =`` store with a computed
right-hand side, an ``options=`` keyword carrying a pre-built variable, and
``bind(**{"options": ...})`` unpacking. None of these existed in ``src/`` at
widening time — the widened scan still finds zero violations.
"""

from __future__ import annotations

import ast
import inspect
import pathlib
import textwrap
from typing import Any

from common.config import OLLAMA_NUM_CTX
from core._loaders import bind_inference, generation_options

_SRC_ROOT = pathlib.Path(__file__).resolve().parents[2] / "src"
_OWNER = pathlib.Path("core") / "_loaders.py"
_OPTIONS_KEYS = frozenset({"num_ctx", "num_predict"})
# Dict-literal keys and dict()-constructor keywords that mean a hand-rolled
# options payload: the two tuning keys plus the "options" bind field itself.
_FORBIDDEN_KEYS = _OPTIONS_KEYS | {"options"}
_USE_OWNER = "use core._loaders.bind_inference (options assembly is owned there)"


def _options_violations(source: str) -> list[str]:
    """Return one message per hand-rolled options site in ``source``."""
    problems: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call):
            func = node.func
            # (1) Any options= keyword on any call — bind or not, literal or
            # variable: the only supported path is bind_inference.
            for kw in node.keywords:
                if kw.arg == "options":
                    problems.append(
                        f"line {node.lineno}: options= keyword argument — {_USE_OWNER}"
                    )
            # (2) dict(num_ctx=...) / dict(options=...) constructor form —
            # the same payload as a dict literal, written to dodge it.
            if isinstance(func, ast.Name) and func.id == "dict":
                for kw in node.keywords:
                    if kw.arg in _FORBIDDEN_KEYS:
                        problems.append(
                            f"line {node.lineno}: dict({kw.arg}=...) constructor — "
                            f"{_USE_OWNER}"
                        )
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if getattr(node, "value", None) is None:
                continue
            # (3) Any ["options"] store, whatever the right-hand side.
            for target in targets:
                if (
                    isinstance(target, ast.Subscript)
                    and isinstance(target.slice, ast.Constant)
                    and target.slice.value == "options"
                ):
                    problems.append(
                        f'line {node.lineno}: ["options"] dict store — {_USE_OWNER}'
                    )
        elif isinstance(node, ast.Dict):
            # (4) Dict literals keyed num_ctx/num_predict/options — including
            # the bind(**{"options": ...}) unpack shape.
            for key in node.keys:
                if isinstance(key, ast.Constant) and key.value in _FORBIDDEN_KEYS:
                    problems.append(
                        f"line {node.lineno}: options dict keyed {key.value!r} — "
                        "use core._loaders.generation_options"
                    )
    return problems


def test_no_hand_rolled_options_outside_owner() -> None:
    problems: list[str] = []
    for path in _SRC_ROOT.rglob("*.py"):
        rel = path.relative_to(_SRC_ROOT)
        if rel == _OWNER:
            continue
        for problem in _options_violations(path.read_text(encoding="utf-8")):
            problems.append(f"{rel}: {problem}")
    assert not problems, (
        "ChatOllama sends ONLY the bound options dict; a hand-rolled dict that "
        "drops num_ctx reloads the model at Ollama's default context and tears "
        "down the prewarmed runner (shipped 3x: 54db889, edced0c, 40d418a). "
        f"Build options through core._loaders.bind_inference: {problems}"
    )


def test_owner_module_defines_the_supported_bind_path() -> None:
    source = (_SRC_ROOT / "core" / "_loaders.py").read_text(encoding="utf-8")
    names = {
        node.name
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.FunctionDef)
    }
    assert {"generation_options", "bind_inference", "bind_warmup_llm"} <= names


def test_generation_options_always_pins_num_ctx() -> None:
    opts = generation_options(num_predict=256)
    assert opts["num_ctx"] == OLLAMA_NUM_CTX
    assert opts["num_predict"] == 256
    assert "temperature" not in opts
    assert "top_p" not in opts
    assert "think" not in opts


def test_generation_options_cannot_drop_num_ctx() -> None:
    # No override path may exist: num_ctx is not a parameter at all.
    params = inspect.signature(generation_options).parameters
    assert "num_ctx" not in params
    opts = generation_options(num_predict=1024, temperature=0, top_p=0.8, think=False)
    assert opts["num_ctx"] == OLLAMA_NUM_CTX
    assert opts["num_predict"] == 1024
    assert opts["temperature"] == 0.0
    assert isinstance(opts["temperature"], float)
    assert opts["top_p"] == 0.8
    assert opts["think"] is False


class _CapturingLLM:
    def __init__(self) -> None:
        self.bind_calls: list[dict[str, Any]] = []

    def bind(self, **kwargs: Any) -> _CapturingLLM:
        self.bind_calls.append(kwargs)
        return self


def test_bind_inference_forwards_options_and_extra_bind_fields() -> None:
    llm = _CapturingLLM()
    bound = bind_inference(
        llm,
        num_predict=512,
        temperature=0.0,
        top_p=0.8,
        think=False,
        format="json",
        reasoning=False,
    )
    assert bound is llm
    kwargs = llm.bind_calls[0]
    assert kwargs["options"]["num_ctx"] == OLLAMA_NUM_CTX
    assert kwargs["options"]["num_predict"] == 512
    assert kwargs["format"] == "json"
    assert kwargs["reasoning"] is False


def test_bind_inference_omits_options_without_num_predict() -> None:
    # Without options ChatOllama uses the construction-time instance fields
    # (which carry num_ctx), so this path cannot trigger a reload.
    llm = _CapturingLLM()
    bind_inference(llm, response_format={"type": "json_object"})
    assert llm.bind_calls[0] == {"response_format": {"type": "json_object"}}


def test_bind_inference_passes_through_objects_without_bind() -> None:
    sentinel = object()
    assert bind_inference(sentinel, num_predict=1) is sentinel


def test_gate_rejects_the_pre_fix_implementations() -> None:
    """Every shipped num_ctx-omission shape must fail the detector."""
    warmup = textwrap.dedent(
        """
        warm_llm = (
            llm.bind(options={"num_predict": 1, "think": False, "temperature": 0.0})
            if hasattr(llm, "bind")
            else llm
        )
        """
    )
    grade = textwrap.dedent(
        """
        json_llm = llm.bind(
            format="json",
            reasoning=False,
            options={"think": False, "num_predict": 256, "temperature": 0.0},
        )
        """
    )
    condense = textwrap.dedent(
        """
        cond_llm = llm.bind(
            reasoning=False,
            options={
                "think": False,
                "num_predict": int(QUERY_CONDENSATION_CONFIG.get("num_predict", 256)),
                "temperature": float(QUERY_CONDENSATION_CONFIG.get("temperature", 0.0)),
            },
        )
        """
    )
    generate_subscript = textwrap.dedent(
        """
        bind_kwargs: dict[str, Any] = {"response_format": {"type": "json_object"}}
        bind_kwargs["options"] = {
            "num_ctx": OLLAMA_NUM_CTX,
            "num_predict": int(num_predict),
        }
        json_llm = llm.bind(**bind_kwargs)
        """
    )
    for source in (warmup, grade, condense, generate_subscript):
        assert _options_violations(source), source


def test_gate_rejects_the_widened_bypass_shapes() -> None:
    """Every bypass around the original Dict-only check must fail."""
    # dict() constructor form (no ast.Dict literal anywhere).
    dict_ctor = "opts = dict(num_predict=256)\njson_llm = llm.bind(**opts)"
    # ["options"] store with a computed right-hand side (not a Dict literal).
    computed_store = textwrap.dedent("""
        bind_kwargs: dict[str, Any] = {"response_format": {"type": "json_object"}}
        bind_kwargs["options"] = build_preset(num_predict=256)
        json_llm = llm.bind(**bind_kwargs)
    """)
    # options= keyword carrying a pre-built variable (not a Dict literal).
    options_var = "json_llm = ChatOllama(model=m, options=preset_opts)"
    # bind(**{"options": ...}) unpacking of a forbidden-keyed literal.
    unpack_literal = 'json_llm = llm.bind(**{"options": {"num_predict": 1}})'
    for source in (dict_ctor, computed_store, options_var, unpack_literal):
        assert _options_violations(source), source
