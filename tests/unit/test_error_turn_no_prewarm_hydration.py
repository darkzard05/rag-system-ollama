"""An error turn must not receive prewarm PDF annotations.

Behavior under test through the real streaming render path: when the
stream fails after citations were noted, _finalize_pdf_side_effects
skips annotation for the error turn, and the already-submitted
prewarm future completing later must not write pdf_annotations. A
successful turn still hydrates annotations from the same future.
"""

import contextlib
from concurrent.futures import Future

import common.async_worker as async_worker
import ui.components.chat as chat
import ui.components.streaming_core as streaming_core
from api.stream_pipeline import StreamChunk
from core.session import SessionManager
from ui.components.chat import _render_streaming_with_write_stream

SID = "error-turn-prewarm-sid"
MSG_ID = "error-turn-prewarm-msg"
DOCUMENTS = [
    {
        "page_content": "hello world unique error turn",
        "metadata": {"page": 1, "file_hash": "h1"},
    }
]
CITATIONS = [{"doc_id": "x", "page": 1}]


class _FakePlaceholder:
    def caption(self, *args, **kwargs): ...

    def markdown(self, *args, **kwargs): ...

    def empty(self): ...

    @contextlib.contextmanager
    def container(self):
        yield


@contextlib.contextmanager
def _fake_chat_message(*args, **kwargs):
    yield


def _fake_write_stream(generator):
    accumulated = ""
    for piece in generator:
        accumulated += str(piece)
    return accumulated


def _clear_registries() -> None:
    from ui.components import reference_plan as rp

    with rp._registry_lock:
        rp._ACTIVE_PLANS.clear()
        rp._PREWARM_FUTURES.clear()
        rp._PREWARM_FILE_HASH.clear()
        rp._PREWARM_PLAN_HASH.clear()
        rp._PREWARM_CALLBACK_ATTACHED.clear()
        rp._PREWARM_TURN_HASH.clear()
    rp._DOCS_SIG_CACHE.clear()


def _run_render(monkeypatch, *, fail: bool) -> Future:
    _clear_registries()
    SessionManager.reset_all_state(SID)
    SessionManager.set_session_id(SID)
    SessionManager.set("pdf_file_path", "dummy.pdf", session_id=SID)
    SessionManager.set("file_hash", "h1", session_id=SID)
    SessionManager.set("file_name", "dummy.pdf", session_id=SID)
    SessionManager.set("is_generating_answer", True, session_id=SID)
    SessionManager.set("active_stream_msg_id", MSG_ID, session_id=SID)
    SessionManager.set("last_selected_model", "m", session_id=SID)
    SessionManager.set("generation_cancel", False, session_id=SID)
    SessionManager.add_message("user", "q", session_id=SID)
    SessionManager.add_message(
        "assistant", "", msg_type="streaming", msg_id=MSG_ID, session_id=SID
    )

    fut: Future = Future()
    captured_coros: list = []

    class FakeAsyncWorker:
        def submit(self, coro):
            captured_coros.append(coro)
            return fut

    monkeypatch.setattr(async_worker, "AsyncWorker", FakeAsyncWorker)

    def fake_stream_chunks(query, model_name, session_id):
        yield StreamChunk(metadata={"documents": DOCUMENTS})
        yield StreamChunk(citations=CITATIONS)
        if fail:
            raise RuntimeError("synthetic streaming failure after citations")
        yield StreamChunk(content="final answer")

    monkeypatch.setattr(streaming_core, "stream_chunks", fake_stream_chunks)
    monkeypatch.setattr(chat.st, "chat_message", _fake_chat_message)
    monkeypatch.setattr(chat.st, "empty", lambda: _FakePlaceholder())
    monkeypatch.setattr(chat.st, "write_stream", _fake_write_stream)

    _render_streaming_with_write_stream(
        {"msg_id": MSG_ID, "query": "q"}, SID, query="q"
    )
    for coro in captured_coros:
        coro.close()
    return fut


def test_error_turn_gets_no_prewarm_annotations(monkeypatch) -> None:
    fut = _run_render(monkeypatch, fail=True)
    message = SessionManager.get_messages(session_id=SID)[-1]
    assert message.get("error")

    fut.set_result([{"page": 1, "x0": 0, "y0": 0, "x1": 1, "y1": 1}])

    assert SessionManager.get("pdf_annotations", None, SID) is None


def test_early_completion_annotations_cleared_on_error_finalize(monkeypatch) -> None:
    """Prewarm finishing mid-stream (before the error persists) is undone."""
    from ui.components.reference_plan import note_stream_references
    from ui.components.streaming import _finalize_pdf_side_effects

    _clear_registries()
    SessionManager.reset_all_state(SID)
    SessionManager.set_session_id(SID)
    SessionManager.set("pdf_file_path", "dummy.pdf", session_id=SID)
    SessionManager.set("file_hash", "h1", session_id=SID)
    SessionManager.set("is_generating_answer", True, session_id=SID)
    SessionManager.add_message("user", "q", session_id=SID)
    SessionManager.add_message(
        "assistant", "", msg_type="streaming", msg_id=MSG_ID, session_id=SID
    )

    fut: Future = Future()
    captured: list = []

    class FakeAsyncWorker:
        def submit(self, coro):
            captured.append(coro)
            return fut

    monkeypatch.setattr(async_worker, "AsyncWorker", FakeAsyncWorker)
    plan = note_stream_references(
        SID, MSG_ID, DOCUMENTS, CITATIONS, extractor=lambda docs: []
    )
    assert plan is not None
    fut.set_result([{"page": 1, "x0": 0, "y0": 0, "x1": 1, "y1": 1}])
    assert SessionManager.get("pdf_annotations", None, SID) is not None

    SessionManager.add_message(
        "assistant",
        "partial answer",
        msg_type="general",
        msg_id=MSG_ID,
        documents=DOCUMENTS,
        citations=CITATIONS,
        metrics={},
        thought="",
        processed_content=None,
        cancelled=False,
        error="synthetic streaming failure",
        session_id=SID,
    )
    _finalize_pdf_side_effects(SID, MSG_ID)
    for coro in captured:
        coro.close()

    assert SessionManager.get("pdf_annotations", None, SID) in (None, [])


def test_consume_error_path_clears_annotations_and_plan(monkeypatch) -> None:
    """consume_stream_into_message error path finalizes PDF side effects."""
    import ui.components.streaming as streaming_mod
    from ui.components import reference_plan as rp
    from ui.components.streaming import consume_stream_into_message

    SessionManager.reset_all_state(SID)
    SessionManager.set_session_id(SID)
    SessionManager.set("pdf_file_path", "dummy.pdf", session_id=SID)
    SessionManager.set("file_hash", "h1", session_id=SID)

    fut: Future = Future()
    captured: list = []

    class FakeAsyncWorker:
        def submit(self, coro):
            captured.append(coro)
            return fut

    monkeypatch.setattr(async_worker, "AsyncWorker", FakeAsyncWorker)

    def fake_chunks(query, model_name, session_id):
        yield StreamChunk(metadata={"documents": DOCUMENTS})
        yield StreamChunk(citations=CITATIONS)
        fut.set_result([{"page": 1, "x0": 0, "y0": 0, "x1": 1, "y1": 1}])
        raise RuntimeError("synthetic failure after citations")

    monkeypatch.setattr(streaming_mod, "stream_chunks", fake_chunks)
    result = consume_stream_into_message(SID, "q", "m", msg_id=MSG_ID)
    for coro in captured:
        coro.close()

    assert result is not None and result.get("error")
    assert SessionManager.get("pdf_annotations", None, SID) in (None, [])
    with rp._registry_lock:
        assert (SID, MSG_ID) not in rp._ACTIVE_PLANS
        assert (SID, MSG_ID) not in rp._PREWARM_TURN_HASH


def _racing_future(interleave) -> Future:
    fired = {"done": False}

    class RacingFuture(Future):
        def result(self, timeout=None):
            if not fired["done"]:
                fired["done"] = True
                interleave()
            return super().result(timeout)

    return RacingFuture()


def _setup_streaming_turn(monkeypatch, fut: Future) -> list:
    from ui.components.reference_plan import note_stream_references

    _clear_registries()
    SessionManager.reset_all_state(SID)
    SessionManager.set_session_id(SID)
    SessionManager.set("pdf_file_path", "dummy.pdf", session_id=SID)
    SessionManager.set("file_hash", "h1", session_id=SID)
    SessionManager.set("is_generating_answer", True, session_id=SID)
    SessionManager.add_message("user", "q", session_id=SID)
    SessionManager.add_message(
        "assistant", "", msg_type="streaming", msg_id=MSG_ID, session_id=SID
    )
    captured: list = []

    class FakeAsyncWorker:
        def submit(self, coro):
            captured.append(coro)
            return fut

    monkeypatch.setattr(async_worker, "AsyncWorker", FakeAsyncWorker)
    plan = note_stream_references(
        SID, MSG_ID, DOCUMENTS, CITATIONS, extractor=lambda docs: []
    )
    assert plan is not None
    return captured


def test_callback_rechecks_error_turn_after_interleave(monkeypatch) -> None:
    """Error persisted between attach check and hydration write is honored."""
    from ui.components.streaming import _finalize_pdf_side_effects

    def interleave() -> None:
        SessionManager.add_message(
            "assistant",
            "partial answer",
            msg_type="general",
            msg_id=MSG_ID,
            documents=DOCUMENTS,
            citations=CITATIONS,
            metrics={},
            thought="",
            processed_content=None,
            cancelled=False,
            error="synthetic streaming failure",
            session_id=SID,
        )
        _finalize_pdf_side_effects(SID, MSG_ID)

    fut = _racing_future(interleave)
    captured = _setup_streaming_turn(monkeypatch, fut)
    fut.set_result([{"page": 1, "x0": 0, "y0": 0, "x1": 1, "y1": 1}])
    for coro in captured:
        coro.close()

    assert SessionManager.get("pdf_annotations", None, SID) in (None, [])


def test_callback_rechecks_reset_after_interleave(monkeypatch) -> None:
    """Conversation reset between attach check and write is honored."""

    def interleave() -> None:
        SessionManager.reset_conversation(SID)

    fut = _racing_future(interleave)
    captured = _setup_streaming_turn(monkeypatch, fut)
    fut.set_result([{"page": 1, "x0": 0, "y0": 0, "x1": 1, "y1": 1}])
    for coro in captured:
        coro.close()

    assert SessionManager.get_messages(session_id=SID) == []
    assert SessionManager.get("pdf_annotations", None, SID) in (None, [])


def test_successful_turn_still_hydrates_annotations(monkeypatch) -> None:
    fut = _run_render(monkeypatch, fail=False)
    message = SessionManager.get_messages(session_id=SID)[-1]
    assert not message.get("error")

    fut.set_result([{"page": 1, "x0": 0, "y0": 0, "x1": 1, "y1": 1}])

    annotations = SessionManager.get("pdf_annotations", None, SID)
    assert isinstance(annotations, dict)
    assert annotations.get("annotations")
