"""User-facing UI text must resolve through ``ui.strings.t()`` at render time.

``43c5368`` fixed five verified fixed-language bypasses in one change:

- the Ollama-connection/timeout/concurrency causes in
  ``ui.components.streaming._ERROR_SIGNATURES`` (literal English/Korean text
  plus a Korean config constant);
- the generic build-failure fallback and the cancel reasons in ``main.py``;
- the viewer no-PDF info rendered from a config constant.

The same class still existed in ``main.py`` after that fix (build-start
progress, build-error bubble, model-swap status/error strings) and tests were
even pinning the fixed Korean text (``0bae38c``). This module rejects:

- Streamlit display/widget calls whose text argument is a plain literal,
  a fixed-language f-string, or a ``MSG_*`` config constant;
- ``SessionManager.add_message`` / ``add_status_log`` / ``_finalize_cancelled``
  calls in ``main.py`` carrying fixed-language text;
- a ``_build_failure_message`` return that does not call ``t()``;
- ``_ERROR_SIGNATURES`` causes that are not locale keys resolved by
  ``_stream_error_texts()`` through ``t()``.

It proof-flags the real pre-fix ``43c5368^`` sources and runs locally and in
CI through ``pytest tests/unit``.
"""

from __future__ import annotations

import ast
import pathlib
import subprocess

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SRC = _ROOT / "src"
_UI_ROOT = _SRC / "ui"
_MAIN = _SRC / "main.py"
_STREAMING = _SRC / "ui" / "components" / "streaming.py"

_DISPLAY_FUNCS = {
    "info",
    "warning",
    "error",
    "success",
    "caption",
    "markdown",
    "write",
    "title",
    "header",
    "subheader",
    "toast",
}
_WIDGET_LABEL_FUNCS = {
    "button",
    "download_button",
    "link_button",
    "popover",
    "expander",
    "chat_input",
    "text_input",
    "text_area",
    "selectbox",
    "multiselect",
    "radio",
    "checkbox",
    "toggle",
    "slider",
    "number_input",
    "file_uploader",
}
_HTML_MARKDOWN_FUNCS = {"markdown", "write", "info"}


def _git_show(spec: str) -> str:
    return subprocess.check_output(
        ["git", "show", spec], cwd=_ROOT, text=True, encoding="utf-8"
    )


def _is_t_call(node: ast.AST) -> bool:
    return isinstance(node, ast.Call) and (
        (isinstance(node.func, ast.Name) and node.func.id == "t")
        or (isinstance(node.func, ast.Attribute) and node.func.attr == "t")
    )


def _is_msg_name(node: ast.AST) -> bool:
    if isinstance(node, ast.Name) and node.id.startswith("MSG_"):
        return True
    return isinstance(node, ast.Attribute) and node.attr.startswith("MSG_")


def _is_localized_expr(
    node: ast.AST,
    *,
    allow_html: bool = False,
    icon: bool = False,
    dynamic_fstring: bool = True,
) -> bool:
    """True when ``node`` is locale-resolved or dynamically derived."""
    if _is_t_call(node):
        return True
    if _is_msg_name(node):
        return False
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        text = node.value.strip()
        if not text:
            return True
        if icon and text.startswith((":material/", ":streamlit/")):
            return True
        return bool(allow_html and text.startswith("<"))
    if isinstance(node, ast.JoinedStr):
        # Dynamic f-strings are fine only when some value is itself localized
        # or built from runtime names; a fixed-language f-string is not.
        has_t = any(_is_t_call(sub) for sub in ast.walk(node))
        has_dynamic_name = any(isinstance(sub, ast.Name) for sub in ast.walk(node))
        return has_t or (dynamic_fstring and has_dynamic_name)
    if isinstance(node, ast.Call):
        # t(...).format(...) / helper(...) are accepted; literal builtins are
        # not user-facing text construction and are caught at the leaf above.
        func = node.func
        if isinstance(func, ast.Attribute):
            return _is_localized_expr(func.value)
        return True
    if isinstance(node, ast.BinOp):
        return _is_localized_expr(node.left) or _is_localized_expr(node.right)
    return True


def _streamlit_call_problems(source: str, relpath: str) -> list[str]:
    tree = ast.parse(source)
    problems: list[str] = []
    for node in ast.walk(tree):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "st"
        ):
            continue
        attr = node.func.attr
        if attr in _DISPLAY_FUNCS:
            if node.args:
                arg = node.args[0]
                if not _is_localized_expr(arg, allow_html=attr in _HTML_MARKDOWN_FUNCS):
                    problems.append(
                        f"{relpath}:{node.lineno}: st.{attr} renders a "
                        "fixed-language literal; use ui.strings.t()"
                    )
        elif attr in _WIDGET_LABEL_FUNCS:
            if node.args:
                arg = node.args[0]
                if not _is_localized_expr(arg, icon=attr == "button"):
                    problems.append(
                        f"{relpath}:{node.lineno}: st.{attr} label is a "
                        "fixed-language literal; use ui.strings.t()"
                    )
        elif attr == "tabs" and node.args:
            first = node.args[0]
            if isinstance(first, (ast.List, ast.Tuple)):
                for element in first.elts:
                    if not _is_localized_expr(element):
                        problems.append(
                            f"{relpath}:{node.lineno}: st.tabs label is a "
                            "fixed-language literal; use ui.strings.t()"
                        )
                        break
        for kw in node.keywords:
            if kw.arg not in {"body", "label", "help", "placeholder"}:
                continue
            if not _is_localized_expr(kw.value):
                problems.append(
                    f"{relpath}:{node.lineno}: st.{attr}({kw.arg}=...) is a "
                    "fixed-language literal; use ui.strings.t()"
                )
    return problems


def _main_message_problems(source: str) -> list[str]:
    tree = ast.parse(source)
    problems: list[str] = []

    failure_fn = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_build_failure_message":
            failure_fn = node
            break
    if failure_fn is None:
        problems.append("main.py: _build_failure_message missing")
    else:
        returns = [
            node for node in ast.walk(failure_fn) if isinstance(node, ast.Return)
        ]
        if not returns:
            problems.append("main.py: _build_failure_message has no return")
        for ret in returns:
            if ret.value is None or not _is_t_call(ret.value):
                problems.append(
                    f"main.py:{ret.lineno}: _build_failure_message returns "
                    "fixed-language text; return ui.strings.t(...)"
                )

    def _local_literal_names(fn: ast.AST) -> set[str]:
        names: set[str] = set()
        for sub in ast.walk(fn):
            value: ast.AST | None = None
            targets: list[ast.AST] = []
            if isinstance(sub, ast.Assign):
                value = sub.value
                targets = list(sub.targets)
            elif isinstance(sub, ast.AnnAssign) and sub.value is not None:
                value = sub.value
                targets = [sub.target]
            if value is not None and not _is_localized_expr(
                value, dynamic_fstring=False
            ):
                for target in targets:
                    if isinstance(target, ast.Name):
                        names.add(target.id)
        return names

    def _check_message_calls(fn: ast.AST, literal_names: set[str]) -> None:
        for node in ast.walk(fn):
            if not isinstance(node, ast.Call):
                continue
            content: ast.AST | None = None
            label = ""
            if (
                isinstance(node.func, ast.Name)
                and node.func.id == "_finalize_cancelled"
                and node.args
            ):
                content = node.args[0]
                label = "_finalize_cancelled"
            elif (
                isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "SessionManager"
                and node.func.attr in {"add_message", "add_status_log"}
            ):
                content_index = 1 if node.func.attr == "add_message" else 0
                if len(node.args) > content_index:
                    content = node.args[content_index]
                    label = f"SessionManager.{node.func.attr}"
            if content is None:
                continue
            fixed_literal = (
                isinstance(content, ast.Name) and content.id in literal_names
            )
            if fixed_literal or not _is_localized_expr(content, dynamic_fstring=False):
                problems.append(
                    f"main.py:{node.lineno}: {label} uses fixed-language "
                    "text; pass ui.strings.t(...)"
                )

    functions = [
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    for fn in functions:
        _check_message_calls(fn, _local_literal_names(fn))
    return sorted(set(problems))


def _streaming_error_problems(source: str) -> list[str]:
    tree = ast.parse(source)
    problems: list[str] = []
    texts_fn = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_stream_error_texts":
            texts_fn = node
            break
    if texts_fn is None:
        return [
            "streaming.py: _stream_error_texts missing; _ERROR_SIGNATURES "
            "causes must resolve through ui.strings.t()"
        ]

    localized_keys: set[str] = set()
    returns = [node for node in ast.walk(texts_fn) if isinstance(node, ast.Return)]
    dict_node = None
    if returns and isinstance(returns[-1].value, ast.Dict):
        dict_node = returns[-1].value
    if dict_node is None:
        problems.append("streaming.py: _stream_error_texts must return a dict")
    else:
        for key, value in zip(dict_node.keys, dict_node.values, strict=False):
            if not (isinstance(key, ast.Constant) and isinstance(key.value, str)):
                problems.append(
                    "streaming.py: _stream_error_texts has a non-string key"
                )
                continue
            if not _is_t_call(value):
                problems.append(
                    f"streaming.py: _stream_error_texts[{key.value!r}] is not "
                    "a t() call"
                )
            localized_keys.add(key.value)

    signatures_checked = False
    for node in ast.walk(tree):
        value: ast.AST | None = None
        target_names: list[str] = []
        if isinstance(node, ast.Assign):
            value = node.value
            target_names = [
                target.id for target in node.targets if isinstance(target, ast.Name)
            ]
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            value = node.value
            target_names = [node.target.id]
        if "_ERROR_SIGNATURES" not in target_names:
            continue
        signatures_checked = True
        if not isinstance(value, (ast.Tuple, ast.List)):
            problems.append("streaming.py: _ERROR_SIGNATURES is not a tuple")
            break
        for element in value.elts:
            if not (isinstance(element, ast.Tuple) and len(element.elts) == 3):
                problems.append(
                    "streaming.py: _ERROR_SIGNATURES entry must be "
                    "(signature, cause_key, retryable)"
                )
                continue
            cause = element.elts[1]
            if not (
                isinstance(cause, ast.Constant)
                and isinstance(cause.value, str)
                and cause.value in localized_keys
            ):
                problems.append(
                    "streaming.py: _ERROR_SIGNATURES cause is not a key "
                    "resolved by _stream_error_texts()"
                )
    if not signatures_checked:
        problems.append("streaming.py: _ERROR_SIGNATURES missing")

    if not any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_stream_error_texts"
        for node in ast.walk(tree)
    ):
        problems.append(
            "streaming.py: friendly_error_message does not call _stream_error_texts()"
        )
    return problems


def test_streamlit_ui_text_uses_locale_table() -> None:
    problems: list[str] = []
    for path in sorted(_UI_ROOT.rglob("*.py")):
        if path.name == "strings.py":
            continue
        rel = path.relative_to(_SRC).as_posix()
        problems.extend(_streamlit_call_problems(path.read_text(encoding="utf-8"), rel))
    problems.extend(
        _streamlit_call_problems(
            _MAIN.read_text(encoding="utf-8"), _MAIN.relative_to(_SRC).as_posix()
        )
    )
    assert not problems, (
        "User-facing UI text must not be a fixed-language literal; move it "
        f"into ui.strings.UI_STRINGS with en+ko entries and call t(): {problems}"
    )


def test_main_message_paths_use_locale_table() -> None:
    problems = _main_message_problems(_MAIN.read_text(encoding="utf-8"))
    assert not problems, (
        "main.py user-facing messages must resolve through ui.strings.t() "
        f"at production time: {problems}"
    )


def test_streaming_error_causes_are_locale_keys() -> None:
    problems = _streaming_error_problems(_STREAMING.read_text(encoding="utf-8"))
    assert not problems, (
        "streaming error causes must be keys resolved by "
        f"_stream_error_texts() via t(): {problems}"
    )


def test_gate_rejects_real_pre_fix_fixed_language_sites() -> None:
    old_main = _git_show("43c5368^:src/main.py")
    old_streaming = _git_show("43c5368^:src/ui/components/streaming.py")
    old_viewer = _git_show("43c5368^:src/ui/components/viewer.py")

    main_problems = _main_message_problems(old_main)
    assert any("_build_failure_message" in p for p in main_problems), main_problems
    assert any("_finalize_cancelled" in p for p in main_problems), main_problems
    assert any("add_message" in p for p in main_problems), main_problems

    assert _streaming_error_problems(old_streaming), (
        "expected 43c5368^ literal _ERROR_SIGNATURES causes to be rejected"
    )
    viewer_problems = _streamlit_call_problems(old_viewer, "ui/components/viewer.py")
    assert any("st.info" in p for p in viewer_problems), viewer_problems
