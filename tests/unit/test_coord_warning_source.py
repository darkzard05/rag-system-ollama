"""Coord-cache warnings must read documents from persisted messages.

Behavior under test: when the latest assistant turn's documents carry
coord_cache_error markers (set by document_hydrator), the viewer
renders the localized highlight-load warning exactly once.
"""

from unittest.mock import MagicMock, patch

from core.session import SessionManager
import ui.components.viewer as viewer


def test_coord_warning_renders_from_message_documents() -> None:
    sid = "coord-warning-source"
    SessionManager.reset()
    SessionManager.init_session(sid)
    SessionManager.set_session_id(sid)
    failed_doc = {
        "page_content": "hello",
        "metadata": {
            "coord_cache_error": True,
            "file_path": "failed.pdf",
            "page": 1,
        },
    }
    SessionManager.add_message("user", "q", session_id=sid)
    SessionManager.add_message(
        "assistant",
        "answer",
        msg_type="general",
        msg_id="m1",
        documents=[failed_doc],
        citations=[],
        session_id=sid,
    )

    fake_st = MagicMock()
    with patch.object(viewer, "st", fake_st):
        viewer._render_coord_cache_warnings()

    assert fake_st.warning.call_count == 1
