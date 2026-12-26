"""INT-4: locked controls explain why via tooltips, and the locked modal caption."""

from __future__ import annotations

import inspect

import ui.components.sidebar as sidebar_mod
from ui.strings import UI_STRINGS


def test_locked_caption_keys_complete_en_ko() -> None:
    for key in (
        "sidebar_locked_generating",
        "sidebar_upload_locked_generating_help",
        "sidebar_settings_locked_generating_help",
    ):
        assert UI_STRINGS["en"][key].strip()
        assert UI_STRINGS["ko"][key].strip()


def test_locked_modal_still_renders_caption() -> None:
    source = inspect.getsource(sidebar_mod._render_settings_modal)
    assert 'st.caption(t("sidebar_locked_generating"))' in source
    assert "if is_generating:" in source


def test_sidebar_uses_tooltips_instead_of_inline_locked_caption() -> None:
    content_source = inspect.getsource(sidebar_mod.render_settings_content)
    upload_source = inspect.getsource(sidebar_mod._render_upload_section)
    assert 'st.caption(t("sidebar_locked_generating"))' not in content_source
    assert 't("sidebar_settings_locked_generating_help")' in content_source
    assert 't("sidebar_settings_help")' in inspect.getsource(
        sidebar_mod._render_settings_opener_fragment
    )
    assert 't("sidebar_upload_locked_generating_help")' in upload_source
    assert 't("sidebar_upload_help")' in upload_source
