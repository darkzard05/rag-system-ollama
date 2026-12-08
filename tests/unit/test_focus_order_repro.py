"""Repro for defect 1 (strategy C+D): focus-order mitigation with zero visual space.

The DOM order (input before messages, see ``ui.render_main_content``) is kept
for streaming stability, so the order notice reaches AT users without taking
visual space:

- C: the existing ``inject_custom_css`` JS probe appends the localized notice
  to the chat textarea's accessible name (same f-string pattern as
  ``css_json``), re-applied on every probe run + DOM mutation (self-healing).
- D: the empty-state onboarding panel repeats the notice (first-visit only).
- No permanent caption/element may live in ``render_chat_input_area``.
"""

from __future__ import annotations

import inspect
import json
from unittest.mock import patch

import ui.components.chat as chat_module
import ui.components.chat_build as chat_build_module
import ui.ui as ui_module
from core.session import SessionManager
from ui.strings import UI_STRINGS, set_lang


def test_focus_order_has_zero_space_mitigation() -> None:
    """Zero visual space + AT notice via JS aria wiring + onboarding line."""
    input_src = inspect.getsource(chat_module.render_chat_input_area)
    assert "focus_order_notice" not in input_src, (
        "render_chat_input_area must not render a permanent notice element "
        "(zero visual space; the notice lives in the textarea aria-label)"
    )

    js_src = inspect.getsource(ui_module.inject_custom_css)
    assert "applyA11yLabel" in js_src, "probe must define the aria-label applier"
    assert "aria-label" in js_src, "probe must write the textarea accessible name"
    assert "next !== current" in js_src, (
        "MutationObserver runs per token; identical aria-label must not be rewritten"
    )
    assert "const cached = scrollState.container" in js_src and (
        "cached.isConnected" in js_src
    ), "the scroller lookup must be cached across token deltas"
    assert "scrollState.textarea && scrollState.textarea.isConnected" in js_src, (
        "the textarea lookup must be cached across token deltas"
    )
    assert 't("focus_order_notice")' in js_src, (
        "probe must inject the localized notice (same pattern as css_json)"
    )

    guidance_src = inspect.getsource(chat_build_module._render_guidance_panel)
    assert "focus_order_notice" in guidance_src, (
        "empty-state onboarding must repeat the order notice (first-visit only)"
    )

    assert "focus_order_notice" in UI_STRINGS["en"], "en table needs the key"
    assert "focus_order_notice" in UI_STRINGS["ko"], "ko table needs the key"
    assert UI_STRINGS["en"]["focus_order_notice"].strip()
    assert UI_STRINGS["ko"]["focus_order_notice"].strip()


def test_injected_notice_follows_session_language() -> None:
    """CSS injection runs before the sidebar sets LANG, so it must read the store."""
    sid = "focus_notice_lang"
    SessionManager.reset_all_state(sid)
    SessionManager.set_session_id(sid)
    SessionManager.set("ui_lang", "ko", sid)
    set_lang("en")  # stale global at inject time, exactly as in main()
    try:
        with (
            patch("ui.ui.st") as mock_st,
            patch("ui.ui.inject_header_height_script"),
        ):
            ui_module.inject_custom_css()
        payload = str(mock_st.iframe.call_args.args[0])
        ko = json.dumps(UI_STRINGS["ko"]["focus_order_notice"])
        en = json.dumps(UI_STRINGS["en"]["focus_order_notice"])
        assert ko in payload, "injected notice stayed in the previous language"
        assert en not in payload
    finally:
        set_lang("en")
