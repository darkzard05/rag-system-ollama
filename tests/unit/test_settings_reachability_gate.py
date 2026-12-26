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
