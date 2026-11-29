"""The reset confirmation title must follow the active UI language."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

import ui.components.sidebar as sidebar_mod
import ui.strings as strings
from ui.widget_keys import CONFIRM_RESET_PENDING_KEY


@pytest.mark.parametrize(
    ("lang", "expected_title"),
    [("en", "Confirm Reset All"), ("ko", "전체 초기화 확인")],
)
def test_reset_dialog_title_uses_active_language(
    lang: str, expected_title: str
) -> None:
    """Given a language switch / When reset is requested / Then title matches it."""
    callback = MagicMock()
    with (
        patch.object(strings, "LANG", lang),
        patch("ui.components.sidebar.st") as mock_st,
        patch.object(sidebar_mod, "_confirm_reset_all") as mock_confirm,
    ):
        mock_st.session_state = {CONFIRM_RESET_PENDING_KEY: True}
        mock_st.dialog.return_value = MagicMock()
        sidebar_mod.render_pending_dialogs(callback, callback, callback, callback)
        mock_confirm.assert_called_once_with()

    mock_st.dialog.assert_called_once_with(expected_title)
