"""Error/cancelled turn rendering contracts.

An error turn must not paint the same friendly error twice (once as the
body, once as the error line), and a stopped turn must offer the same
retry action as other dead-end turns instead of ending at a caption.
"""

from unittest.mock import MagicMock, patch

from core.session import SessionManager
from ui.components.chat import render_message
from ui.strings import t

_SID = "error-turn-render-test"


def _setup_session(assistant_kwargs: dict) -> None:
    SessionManager.reset_all_state(_SID)
    SessionManager.set_session_id(_SID)
    SessionManager.add_message("user", "원본 질문", session_id=_SID)
    SessionManager.add_message(
        "assistant",
        assistant_kwargs.pop("content"),
        msg_type="general",
        session_id=_SID,
        **assistant_kwargs,
    )


def _render(content: str, **kwargs):
    with (
        patch("ui.components.chat.st") as mock_st,
        patch("ui.components.common.st") as mock_common_st,
    ):
        mock_st.chat_message.return_value.__enter__.return_value = MagicMock()
        mock_st.button.return_value = False
        render_message(role="assistant", content=content, **kwargs)
    return mock_st, mock_common_st


def test_error_turn_does_not_duplicate_error_string_as_body():
    _setup_session(
        {"content": "ERRTEXT", "msg_id": "e1", "query": "원본 질문", "error": "ERRTEXT"}
    )

    mock_st, mock_common_st = _render(
        "ERRTEXT", msg_id="e1", msg_type="general", error="ERRTEXT"
    )

    markdown_bodies = [c.args[0] for c in mock_st.markdown.call_args_list]
    assert "ERRTEXT" not in markdown_bodies
    error_bodies = [c.args[0] for c in mock_common_st.error.call_args_list]
    assert error_bodies == [f"{t('error_prefix')}ERRTEXT"]


def test_cancelled_turn_with_partial_offers_retry():
    _setup_session(
        {
            "content": "부분 답변",
            "msg_id": "c1",
            "query": "원본 질문",
            "cancelled": True,
        }
    )

    mock_st, _ = _render("부분 답변", msg_id="c1", msg_type="general", cancelled=True)

    captions = [c.args[0] for c in mock_st.caption.call_args_list]
    assert t("caption_stopped_partial") in captions
    assert mock_st.button.call_count >= 1


def test_cancelled_empty_turn_does_not_claim_partial_preserved():
    _setup_session(
        {"content": "", "msg_id": "c2", "query": "원본 질문", "cancelled": True}
    )

    mock_st, _ = _render("", msg_id="c2", msg_type="general", cancelled=True)

    captions = [c.args[0] for c in mock_st.caption.call_args_list]
    assert t("caption_stopped_partial") not in captions
    assert t("status_stopped") in captions
    assert mock_st.button.call_count >= 1
