"""Gate: every settings-dialog control locks while an answer generates.

The same INT-4 omission recurred as the settings UI grew:

- Reset All was disabled during generation in ``c7149da``, then the locked
  controls needed an explanation caption in ``4a98330``;
- the modal's runtime toggles and generation sliders were added without
  ``disabled=is_generating`` in ``c9977e9`` and fixed only after review in
  ``d6d8ba8``;
- the language selector stayed unlocked after that fix.

``test_sidebar_locked_caption.py`` only checked the caption source string, so
it passed while every new widget was live mid-turn. This gate inspects every
interactive ``st.*`` call in ``_render_settings_internal`` and requires a
``disabled`` keyword that references ``is_generating``; a behavior test also
drives the renderer with mocks and asserts all widgets are disabled.
"""

from __future__ import annotations

import ast
import pathlib
import subprocess
from unittest.mock import MagicMock, patch

import ui.components.sidebar as sidebar_mod

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SIDEBAR = pathlib.Path("src/ui/components/sidebar.py")
_WIDGET_ATTRS = {
    "button",
    "checkbox",
    "color_picker",
    "date_input",
    "download_button",
    "file_uploader",
    "link_button",
    "multiselect",
    "number_input",
    "radio",
    "selectbox",
    "slider",
    "text_area",
    "text_input",
    "time_input",
    "toggle",
}


def _uses_is_generating(node: ast.AST) -> bool:
    return any(
        isinstance(child, ast.Name) and child.id == "is_generating"
        for child in ast.walk(node)
    )


def _unlocked_settings_widgets(source: str) -> list[str]:
    tree = ast.parse(source)
    render = next(
        (
            node
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == "_render_settings_internal"
        ),
        None,
    )
    if render is None:
        return ["_render_settings_internal not found"]
    problems: list[str] = []
    for node in ast.walk(render):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not (
            isinstance(func, ast.Attribute)
            and isinstance(func.value, ast.Name)
            and func.value.id == "st"
            and func.attr in _WIDGET_ATTRS
        ):
            continue
        disabled = next(
            (kw.value for kw in node.keywords if kw.arg == "disabled"), None
        )
        if disabled is None:
            problems.append(f"line {node.lineno}: st.{func.attr} has no disabled=")
        elif not _uses_is_generating(disabled):
            problems.append(
                f"line {node.lineno}: st.{func.attr} disabled does not include "
                "is_generating"
            )
    return problems


def _git_show(spec: str) -> str:
    return subprocess.check_output(
        ["git", "show", spec], cwd=_ROOT, text=True, encoding="utf-8"
    )


def _widget_calls(mock_st: MagicMock) -> list[tuple[str, dict]]:
    calls: list[tuple[str, dict]] = []
    for attr in sorted(_WIDGET_ATTRS):
        method = getattr(mock_st, attr)
        for call in method.call_args_list:
            calls.append((attr, call.kwargs))
    return calls


def test_every_settings_widget_locks_during_generation() -> None:
    source = (_ROOT / _SIDEBAR).read_text(encoding="utf-8")
    problems = _unlocked_settings_widgets(source)
    assert not problems, (
        "Settings widgets must pass disabled=is_generating (INT-4 locks the "
        f"settings dialog until the turn ends): {problems}"
    )


def test_settings_render_disables_all_controls_when_generating() -> None:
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
            True,
            False,
            None,
            ["llm-a", "emb-a"],
            ollama_reachable=True,
        )
        calls = _widget_calls(mock_st)

    assert calls, "settings renderer produced no widgets"
    unlocked = [
        f"{attr}({kwargs.get('key')!r})"
        for attr, kwargs in calls
        if kwargs.get("disabled") is not True
    ]
    assert not unlocked, f"settings widgets stayed live mid-generation: {unlocked}"


def test_gate_rejects_real_pre_fix_unlocked_settings_widgets() -> None:
    old_source = _git_show("d6d8ba8^:src/ui/components/sidebar.py")
    problems = _unlocked_settings_widgets(old_source)
    assert any(
        "setting_vector_cache" in p or "has no disabled" in p for p in problems
    ), problems
    assert len(problems) >= 5, problems
