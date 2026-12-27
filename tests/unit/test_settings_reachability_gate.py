"""Gate: a cached model list never substitutes for Ollama reachability.

Reachability was lost when model resolution moved into the settings modal:

- ``c3c8a76`` locked the embedding selector when Ollama was unreachable;
- ``c6ea18b`` deferred model resolution into the dialog and defaulted an
  unknown reachability flag to ``True``, so re-opening with a cached model
  list enabled both selectors while Ollama was down;
- ``d6d8ba8`` added the resolver fallback but still kept the branch shape;
- ``0dbe518`` routed the modal through the resolver, but the resolver itself
  still derived ``reachable`` from the cached or fallback model list, so a
  stale cache or a cache-miss default claimed ``True`` while Ollama was down.

``test_sidebar_embed_gate.py`` only checked the internal renderer with an
explicit ``ollama_reachable=False``, so the modal's cached-list path was
uncovered. This gate rejects constant ``reachable`` assignments in the modal
and behavior-pins cached models plus unknown reachability to the resolver's
real verdict; the proof test flags the real ``d6d8ba8^`` source. It also pins
the resolver itself: reachability must come from the live ``_quick_probe_port``
check, and the proof test flags the pre-fix resolver source.

The enforcement was widened after the same inference shapes survived in three
more signatures (``9758e63`` state): ``main._is_ollama_reachable`` (dead code
deriving the verdict from the cached list — a copy-ready template for the
fixed bug), ``ollama_reachable=True`` parameter defaults in
``sidebar.render_settings_content``/``_render_settings_internal`` (unknown
defaulting to up), and ``ModelListResponse.ollama_reachable: bool = True``
(the wire claiming up when a handler forgets the verdict). The gate now
rejects, across all of ``src/``: boolean constant defaults on any
``*reachable*`` parameter/field, and any function named ``*reachable*`` whose
verdict comes from the sentinel/cached list instead of the live probe.
Proof flags the real pre-fix sources at ``9758e63``.
"""

from __future__ import annotations

import ast
import pathlib
import subprocess
from unittest.mock import patch

import core._loaders as loaders_mod
import ui.components.sidebar as sidebar_mod
from common.config import MSG_ERROR_OLLAMA_NOT_RUNNING

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SIDEBAR = pathlib.Path("src/ui/components/sidebar.py")
_LOADERS = pathlib.Path("src/core/_loaders.py")


def _constant_reachability_violations(source: str) -> list[str]:
    problems: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Assign):
            targets = node.targets
            value = node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets = [node.target]
            value = node.value
        else:
            continue
        if not (isinstance(value, ast.Constant) and isinstance(value.value, bool)):
            continue
        for target in targets:
            if isinstance(target, ast.Name) and target.id == "reachable":
                problems.append(
                    f"line {node.lineno}: reachable hardcoded to {value.value!r}"
                )
    return problems


def _bool_default_violations(source: str) -> list[str]:
    """Reject ``*reachable*`` parameters/fields defaulting to a boolean.

    Unknown reachability must be ``None`` (resolved live by the modal) or
    explicit; a ``True`` default re-creates the ``c6ea18b`` "unknown means
    up" bug inside a signature, where the assignment-based modal detector
    cannot see it.
    """
    problems: list[str] = []
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = node.args
            positional = list(args.posonlyargs) + list(args.args)
            defaults: list[ast.expr | None] = [None] * (
                len(positional) - len(args.defaults)
            ) + list(args.defaults)
            # kw_defaults entries are None when the argument has no default;
            # None never matches the Constant-bool check below.
            pairs = list(zip(positional, defaults, strict=True))
            pairs += list(zip(args.kwonlyargs, args.kw_defaults, strict=True))
            for arg, default in pairs:
                if (
                    "reachable" in arg.arg
                    and isinstance(default, ast.Constant)
                    and isinstance(default.value, bool)
                ):
                    problems.append(
                        f"line {node.lineno}: {arg.arg} defaults to "
                        f"{default.value!r}; unknown must be None"
                    )
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            target = node.target
            value = node.value
            if (
                isinstance(target, ast.Name)
                and "reachable" in target.id
                and isinstance(value, ast.Constant)
                and isinstance(value.value, bool)
            ):
                problems.append(
                    f"line {node.lineno}: {target.id} defaults to "
                    f"{value.value!r}; the verdict must be stated, never defaulted"
                )
    return problems


def _cached_list_verdict_violations(source: str) -> list[str]:
    """Reject ``*reachable*`` functions inferring from the cached model list.

    The only supported verdict sources are the live ``_quick_probe_port``
    probe (directly or through ``resolve_available_models_for_ui``). A
    function whose name promises a reachability verdict but whose body reads
    the sentinel/cached list is the ``0dbe518``/``4746b2d`` inference shape.
    """
    problems: list[str] = []
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if "reachable" not in node.name:
            continue
        probes_live = False
        reads_cache = False
        for child in ast.walk(node):
            if isinstance(child, ast.Call) and _call_target_name(child.func) in {
                "_quick_probe_port",
                "resolve_available_models_for_ui",
            }:
                probes_live = True
            if isinstance(child, ast.Name) and child.id in {
                "MSG_ERROR_OLLAMA_NOT_RUNNING",
                "_get_available_models_cached",
            }:
                reads_cache = True
        if reads_cache and not probes_live:
            problems.append(
                f"{node.name}:{node.lineno} infers reachability from the "
                "cached model list; use the live probe"
            )
    return problems


def _call_target_name(func: ast.expr) -> str | None:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def _git_show(spec: str) -> str:
    return subprocess.check_output(
        ["git", "show", spec], cwd=_ROOT, text=True, encoding="utf-8"
    )


def _reachability_inference_violations(source: str) -> list[str]:
    """Reject resolver reachability that the cached model list decides."""
    problems: list[str] = []
    tree = ast.parse(source)
    resolver = next(
        (
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef)
            and node.name == "resolve_available_models_for_ui"
        ),
        None,
    )
    if resolver is None:
        return ["resolve_available_models_for_ui not found"]
    for node in ast.walk(resolver):
        if isinstance(node, ast.Assign):
            targets = node.targets
            value = node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets = [node.target]
            value = node.value
        else:
            continue
        if not any(isinstance(t, ast.Name) and t.id == "reachable" for t in targets):
            continue
        probes = [
            call
            for call in ast.walk(value)
            if isinstance(call, ast.Call)
            and isinstance(call.func, ast.Name)
            and call.func.id == "_quick_probe_port"
        ]
        if not probes:
            problems.append(
                f"line {node.lineno}: reachable is not derived from the live probe"
            )
        if any(
            isinstance(n, ast.Name) and n.id == "MSG_ERROR_OLLAMA_NOT_RUNNING"
            for n in ast.walk(value)
        ):
            problems.append(
                f"line {node.lineno}: reachable is inferred from the cached model list"
            )
    return problems


def test_reachability_is_never_hardcoded_in_settings_modal() -> None:
    source = (_ROOT / _SIDEBAR).read_text(encoding="utf-8")
    problems = _constant_reachability_violations(source)
    assert not problems, (
        "Settings reachability must come from the explicit argument or "
        f"resolve_available_models_for_ui(), never a constant: {problems}"
    )


def test_cached_models_with_unknown_reachability_uses_resolver() -> None:
    with (
        patch("ui.components.sidebar.st") as mock_st,
        patch("ui.components.sidebar._render_settings_internal") as render_internal,
        patch(
            "core._loaders.resolve_available_models_for_ui",
            return_value=(["llm-a", "emb-a"], False),
        ) as resolver,
    ):
        mock_st.session_state.get.return_value = ["llm-a", "emb-a"]
        sidebar_mod._render_settings_modal(
            lambda: None,
            lambda: None,
            lambda: None,
            lambda: None,
            False,
            False,
            None,
            ["llm-a", "emb-a"],
            None,
        )

    resolver.assert_called_once_with()
    assert render_internal.call_args.args[8] is False, (
        "cached models must not force selectors enabled when Ollama is down"
    )


def test_explicit_reachability_is_respected_without_resolver() -> None:
    with (
        patch("ui.components.sidebar.st") as mock_st,
        patch("ui.components.sidebar._render_settings_internal") as render_internal,
        patch("core._loaders.resolve_available_models_for_ui") as resolver,
    ):
        mock_st.session_state.get.return_value = ["llm-a", "emb-a"]
        sidebar_mod._render_settings_modal(
            lambda: None,
            lambda: None,
            lambda: None,
            lambda: None,
            False,
            False,
            None,
            ["llm-a", "emb-a"],
            False,
        )

    resolver.assert_not_called()
    assert render_internal.call_args.args[8] is False


def test_gate_rejects_real_pre_fix_reachability_default() -> None:
    old_source = _git_show("d6d8ba8^:src/ui/components/sidebar.py")
    problems = _constant_reachability_violations(old_source)
    assert any("reachable hardcoded to True" in p for p in problems), problems


def test_resolver_reports_down_when_live_probe_fails_with_cached_models(
    monkeypatch,
) -> None:
    """A stale success cache must not claim Ollama is up."""
    monkeypatch.setattr(loaders_mod, "get_available_models", lambda **kwargs: ["llm-a"])
    monkeypatch.setattr(
        loaders_mod, "_quick_probe_port", lambda url, timeout_seconds=0.05: False
    )

    models, reachable = loaders_mod.resolve_available_models_for_ui()

    assert reachable is False, (
        "cached models forced reachable=True while the live probe says down"
    )
    assert models == ["llm-a"]


def test_resolver_reports_up_when_probe_succeeds_despite_cached_failure(
    monkeypatch,
) -> None:
    """A cached failure sentinel must not claim down once Ollama answers."""
    monkeypatch.setattr(
        loaders_mod,
        "get_available_models",
        lambda **kwargs: ["llm-a", MSG_ERROR_OLLAMA_NOT_RUNNING],
    )
    monkeypatch.setattr(
        loaders_mod, "_quick_probe_port", lambda url, timeout_seconds=0.05: True
    )

    models, reachable = loaders_mod.resolve_available_models_for_ui()

    assert reachable is True, (
        "cached failure sentinel forced reachable=False while the live probe says up"
    )
    assert models == ["llm-a"]


def test_resolver_reachability_comes_from_live_probe() -> None:
    source = (_ROOT / _LOADERS).read_text(encoding="utf-8")
    problems = _reachability_inference_violations(source)
    assert not problems, (
        "Resolver reachability must come from the live port probe, never from "
        f"the cached or fallback model list: {problems}"
    )


def test_gate_rejects_real_pre_fix_resolver_reachability() -> None:
    old_source = _git_show("4746b2d:src/core/_loaders.py")
    problems = _reachability_inference_violations(old_source)
    assert any("live probe" in p for p in problems), problems
    assert any("cached model list" in p for p in problems), problems


def test_no_src_module_defaults_a_reachability_flag_to_a_boolean() -> None:
    problems: list[str] = []
    for path in sorted((_ROOT / "src").rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        for problem in _bool_default_violations(source):
            problems.append(f"{path.relative_to(_ROOT)}: {problem}")
    assert not problems, (
        "Reachability flags have no boolean default: unknown is None (the "
        "modal resolves it live), and wire/response fields state the verdict. "
        f"A True default re-creates the c6ea18b bug in a signature: {problems}"
    )


def test_no_src_function_infers_a_reachability_verdict_from_the_cache() -> None:
    problems: list[str] = []
    for path in sorted((_ROOT / "src").rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        for problem in _cached_list_verdict_violations(source):
            problems.append(f"{path.relative_to(_ROOT)}: {problem}")
    assert not problems, (
        "A function named *reachable* must take its verdict from the live "
        "_quick_probe_port probe; the sentinel/cached model list is not a "
        f"reachability signal: {problems}"
    )


def test_gate_rejects_real_pre_fix_boolean_defaults() -> None:
    sidebar_source = _git_show("9758e63:src/ui/components/sidebar.py")
    sidebar_problems = _bool_default_violations(sidebar_source)
    assert len(sidebar_problems) == 2, sidebar_problems
    schema_source = _git_show("9758e63:src/api/schemas.py")
    schema_problems = _bool_default_violations(schema_source)
    assert any("ollama_reachable" in p for p in schema_problems), schema_problems


def test_gate_rejects_real_pre_fix_cached_list_verdict() -> None:
    old_source = _git_show("9758e63:src/main.py")
    problems = _cached_list_verdict_violations(old_source)
    assert any("_is_ollama_reachable" in p for p in problems), problems


def test_internal_renderer_fails_closed_on_unknown_reachability() -> None:
    """ollama_reachable=None disables both selectors; it never claims up."""
    with (
        patch("ui.components.sidebar.st") as mock_st,
        patch(
            "core.model_catalog.get_filtered_models",
            return_value={"llm": ["llm-a"], "embedding": ["emb-a"]},
        ),
    ):
        mock_st.button.return_value = False
        mock_st.session_state.get.return_value = 0
        mock_st.columns.side_effect = lambda spec, *a, **k: (mock_st,) * len(spec)
        sidebar_mod._render_settings_internal(
            lambda: None,
            lambda: None,
            lambda: None,
            lambda: None,
            False,
            False,
            None,
            ["llm-a", "emb-a"],
            None,
        )

    disabled = {
        call.kwargs.get("key"): call.kwargs.get("disabled")
        for call in mock_st.selectbox.call_args_list
        if call.kwargs.get("key")
        in {"model_selector_d0", "embedding_model_selector_d0"}
    }
    assert disabled == {
        "model_selector_d0": True,
        "embedding_model_selector_d0": True,
    }, disabled
