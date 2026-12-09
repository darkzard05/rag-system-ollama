"""Per-message stream HTML caches must not survive a conversation reset.

Behavior under test: _stream_html_<msg_id> session-state entries are
removed by New Chat, and timeline rendering prunes entries whose
message no longer exists (e.g. after a document-switch reset).
"""

import streamlit as st

import ui.components.chat as chat
from core.session import SessionManager


def _seed_session(sid: str) -> None:
    SessionManager.reset()
    SessionManager.init_session(sid)
    SessionManager.set_session_id(sid)


def test_new_chat_clears_stream_html_caches() -> None:
    import src.main as main_module

    sid = "stream-html-newchat"
    _seed_session(sid)
    st.session_state["_stream_html_m1"] = {"raw": "a", "html": "a"}
    st.session_state["_stream_html_m2"] = {"raw": "b", "html": "b"}
    try:
        main_module.on_new_chat()
        assert "_stream_html_m1" not in st.session_state
        assert "_stream_html_m2" not in st.session_state
    finally:
        for key in ("_stream_html_m1", "_stream_html_m2"):
            st.session_state.pop(key, None)


def test_new_chat_discards_prewarm_plans_for_the_session() -> None:
    import src.main as main_module
    from ui.components import reference_plan as rp

    sid = "stream-html-newchat-prewarm"
    _seed_session(sid)
    key = (sid, "m1")
    with rp._registry_lock:
        rp._ACTIVE_PLANS[key] = object()  # type: ignore[assignment]
        rp._PREWARM_TURN_HASH[key] = "hash"
        rp._PREWARM_TURN_SEQ[key] = 7
        rp._PREWARM_TURN_FUTURE[key] = 123
        rp._PREWARM_SESSION_SEQ[sid] = 7
    try:
        main_module.on_new_chat()
        with rp._registry_lock:
            assert key not in rp._ACTIVE_PLANS
            assert key not in rp._PREWARM_TURN_HASH
            assert key not in rp._PREWARM_TURN_SEQ
            # Tombstone + bumped sequence: a late completion still reads
            # as superseded instead of hydrating the fresh timeline.
            assert rp._PREWARM_TURN_FUTURE[key] == -1
            assert rp._PREWARM_SESSION_SEQ[sid] != 7
    finally:
        with rp._registry_lock:
            rp._PREWARM_TURN_FUTURE.pop(key, None)


def test_timeline_prunes_stale_stream_html_caches(monkeypatch) -> None:
    sid = "stream-html-prune"
    _seed_session(sid)
    st.session_state["_stream_html_stale"] = {"raw": "x", "html": "x"}
    monkeypatch.setattr(chat, "_render_guidance_panel", lambda: None)
    monkeypatch.setattr(chat, "render_autoscroll_sentinel", lambda *a, **k: None)
    try:
        chat._render_unified_timeline(sid)
        assert "_stream_html_stale" not in st.session_state
    finally:
        st.session_state.pop("_stream_html_stale", None)
