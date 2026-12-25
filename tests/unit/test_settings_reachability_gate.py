"""Gate: a cached model list never substitutes for Ollama reachability.

Reachability was lost when model resolution moved into the settings modal:

- ``c3c8a76`` locked the embedding selector when Ollama was unreachable;
- ``c6ea18b`` deferred model resolution into the dialog and defaulted an
  unknown reachability flag to ``True``, so re-opening with a cached model
  list enabled both selectors while Ollama was down;
- ``d6d8ba8`` added the resolver fallback but still kept the branch shape.

``test_sidebar_embed_gate.py`` only checked the internal renderer with an
explicit ``ollama_reachable=False``, so the modal's cached-list path was
uncovered. This gate rejects constant ``reachable`` assignments in the modal
and behavior-pins cached models plus unknown reachability to the resolver's
real verdict; the proof test flags the real ``d6d8ba8^`` source.
"""

from __future__ import annotations

import ast
import pathlib
import subprocess
from unittest.mock import patch

import ui.components.sidebar as sidebar_mod

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SIDEBAR = pathlib.Path("src/ui/components/sidebar.py")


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
