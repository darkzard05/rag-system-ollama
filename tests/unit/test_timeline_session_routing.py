"""The timeline renderer must read messages for its session_id argument.

Behavior under test: calling _render_unified_timeline(sid_b) while the
ContextVar session is sid_a renders sid_b's messages, not sid_a's.
"""

from core.session import SessionManager
import ui.components.chat as chat


def test_timeline_reads_messages_for_current_sid(monkeypatch) -> None:
    sid_a, sid_b = "timeline-a", "timeline-b"
    SessionManager.reset()
    SessionManager.init_session(sid_a)
    SessionManager.init_session(sid_b)
    SessionManager.set_session_id(sid_a)
    SessionManager.add_message("user", "hello A", session_id=sid_a)
    SessionManager.add_message("assistant", "answer for A", session_id=sid_a)
    SessionManager.add_message("user", "hello B", session_id=sid_b)
    SessionManager.add_message("assistant", "MESSAGE_FOR_B", session_id=sid_b)

    rendered: list[dict] = []
    monkeypatch.setattr(chat, "render_message", lambda **kw: rendered.append(kw))
    monkeypatch.setattr(chat, "_render_guidance_panel", lambda: None)
    monkeypatch.setattr(
        chat, "_render_build_error_message", lambda msg: rendered.append(msg)
    )
    monkeypatch.setattr(chat, "render_autoscroll_sentinel", lambda *a, **k: None)

    chat._render_unified_timeline(sid_b)

    contents = [r.get("content") for r in rendered if isinstance(r, dict)]
    assert "MESSAGE_FOR_B" in contents
    assert "answer for A" not in contents
