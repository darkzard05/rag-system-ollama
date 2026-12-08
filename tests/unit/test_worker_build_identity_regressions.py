"""Worker/build identity regressions (interrogate Findings 1, 3, 4, 5).

A stale background worker must never terminalize, roll back, or publish over
the newer build that replaced it. Identity is the per-build uuid
``build_token`` everywhere: dispatch capture, worker entry/setup/finalize,
the pipeline committed-identity snapshot, the session retriever cache heal,
and the generic ``build_state`` read/write paths. Same-file replacements
share hash/path (and often the started_at tick) but never the token.
"""

from __future__ import annotations

import pytest
from langchain_core.embeddings import Embeddings

import main
from core.build_state import (
    BuildPhase,
    complete_build,
    fail_build,
    initial_build_state,
    is_terminal,
)
from core.pipeline_builder import _COMMITTED_FILE_KEY, PipelineBuilder
from core.resource_manager import get_resource_manager
from core.session import SessionManager


@pytest.fixture(autouse=True)
def _clean_sessions():
    SessionManager.reset()
    yield
    SessionManager.reset()


def _plant_newer(session: dict, started_at: float | None = None) -> None:
    """Replace the stored build with a same-file newer build (token B)."""
    newer = initial_build_state("doc.pdf", "samehash")
    if started_at is not None:
        newer.started_at = started_at
    newer.build_token = "B" * 32
    session["build_state"] = newer
    session["is_building_rag"] = True


# ---------------------------------------------------------------- F1(ii)


@pytest.mark.asyncio
async def test_dispatch_failure_does_not_kill_replaced_build(monkeypatch):
    sid = "reg_safe_dispatch"
    SessionManager.init_session(sid)
    SessionManager.set("new_file_uploaded", True, session_id=sid)
    SessionManager.set("last_uploaded_file_name", "doc.pdf", session_id=sid)
    SessionManager.set("file_hash", "samehash", session_id=sid)
    SessionManager.set("pdf_file_path", "doc.pdf", session_id=sid)
    SessionManager.init_build_state("doc.pdf", "samehash", session_id=sid)
    SessionManager.set("is_building_rag", True, session_id=sid)

    session = SessionManager._get_state(sid)
    session["pending_upload_persist"] = {
        "target_path": "doc.pdf",
        "needs_write": False,
        "file_hash": "samehash",
    }

    def failing_dispatch(coro, current_sid):
        coro.close()
        _plant_newer(session)
        raise RuntimeError("dispatch failed")

    monkeypatch.setattr("common.utils.run_in_background_worker", failing_dispatch)
    SessionManager.set_session_id(sid)
    main._handle_pending_tasks()

    current = SessionManager.get_build_state(session_id=sid)
    assert current is not None
    assert current.build_token == "B" * 32
    assert not is_terminal(current.phase)
    assert current.phase == BuildPhase.PREPARING
    assert SessionManager.get("is_building_rag", session_id=sid) is True


# ---------------------------------------------------------------- F1(iii)


@pytest.mark.asyncio
async def test_stale_setup_failure_does_not_kill_newer_build(monkeypatch):
    sid = "reg_stale_setup"
    SessionManager.init_session(sid)
    session = SessionManager._get_state(sid)

    stale_a = SessionManager.init_build_state("doc.pdf", "samehash", session_id=sid)
    newer_b = SessionManager.init_build_state("doc.pdf", "samehash", session_id=sid)
    session["file_hash"] = "samehash"

    def boom(*args, **kwargs):
        raise RuntimeError("stale worker A flush failed")

    monkeypatch.setattr(main, "_flush_pending_upload", boom)
    await main._bg_rebuild_task(
        session_id=sid,
        file_name="doc.pdf",
        file_path="doc.pdf",
        embedder_name=None,
        expected_file_hash="samehash",
        expected_build_token=stale_a.build_token,
    )

    current = SessionManager.get_build_state(session_id=sid)
    assert current is not None
    assert current.build_token == newer_b.build_token
    assert current.phase == BuildPhase.PREPARING
    assert SessionManager.get("is_building_rag", session_id=sid) is True


@pytest.mark.asyncio
async def test_setup_failure_after_same_file_replacement_skips_terminalize(
    monkeypatch,
):
    """Replacement lands during flush: the setup-failure path stays scoped."""
    sid = "reg_setup_race"
    SessionManager.init_session(sid)
    session = SessionManager._get_state(sid)
    stale_a = SessionManager.init_build_state("doc.pdf", "samehash", session_id=sid)
    session["file_hash"] = "samehash"

    def boom_then_replace(*args, **kwargs):
        _plant_newer(session)
        raise RuntimeError("flush exploded after replacement")

    monkeypatch.setattr(main, "_flush_pending_upload", boom_then_replace)
    await main._bg_rebuild_task(
        session_id=sid,
        file_name="doc.pdf",
        file_path="doc.pdf",
        embedder_name=None,
        expected_file_hash="samehash",
        expected_build_token=stale_a.build_token,
    )

    current = SessionManager.get_build_state(session_id=sid)
    assert current is not None
    assert current.build_token == "B" * 32
    assert current.phase == BuildPhase.PREPARING
    assert SessionManager.get("is_building_rag", session_id=sid) is True


@pytest.mark.asyncio
async def test_owned_setup_failure_still_terminalizes(monkeypatch):
    """The token-threaded legit path keeps the anti-stranding terminalize."""
    sid = "reg_owned_setup_fail"
    SessionManager.init_session(sid)
    owned = SessionManager.init_build_state("doc.pdf", "samehash", session_id=sid)

    def boom(*args, **kwargs):
        raise RuntimeError("owned flush failed")

    monkeypatch.setattr(main, "_flush_pending_upload", boom)
    await main._bg_rebuild_task(
        session_id=sid,
        file_name="doc.pdf",
        file_path="doc.pdf",
        embedder_name=None,
        expected_file_hash="samehash",
        expected_build_token=owned.build_token,
    )

    current = SessionManager.get_build_state(session_id=sid)
    assert current is not None
    assert current.build_token == owned.build_token
    assert current.phase == BuildPhase.ERROR
    assert SessionManager.get("is_building_rag", session_id=sid) is False


# ---------------------------------------------------------------- F1(i,iv)


@pytest.mark.asyncio
async def test_stale_worker_cancel_uses_token_not_started_at(monkeypatch):
    """Same file + identical started_at tick, different token: stale A must
    not cancel newer B (Windows time-tick collisions make started_at tie)."""
    sid = "reg_cancel_token"
    SessionManager.init_session(sid)
    session = SessionManager._get_state(sid)
    session["file_hash"] = "samehash"
    worker_a = SessionManager.init_build_state("doc.pdf", "samehash", session_id=sid)
    inserted = {"done": False}

    def hooked_get(key, default=None, session_id=None, create=False):
        if key == "rebuild_cancelled" and not inserted["done"]:
            inserted["done"] = True
            _plant_newer(session, started_at=worker_a.started_at)
            session["rebuild_cancelled"] = True
            return True
        if key == "rebuild_cancelled":
            return session.get("rebuild_cancelled", default)
        return session.get(key, default)

    monkeypatch.setattr(
        SessionManager,
        "get",
        classmethod(
            lambda cls, key, default=None, session_id=None, create=False: hooked_get(
                key, default, session_id, create
            )
        ),
    )
    await main._bg_rebuild_task(
        session_id=sid,
        file_name="doc.pdf",
        file_path="doc.pdf",
        embedder_name=None,
        expected_file_hash="samehash",
    )

    current = session.get("build_state")
    assert current is not None
    assert current.build_token == "B" * 32
    assert not is_terminal(current.phase)
    assert current.phase == BuildPhase.PREPARING


@pytest.mark.asyncio
async def test_stale_worker_success_uses_token_not_started_at(monkeypatch):
    sid = "reg_success_token"
    SessionManager.init_session(sid)
    session = SessionManager._get_state(sid)
    session["file_hash"] = "samehash"
    worker_a = SessionManager.init_build_state("doc.pdf", "samehash", session_id=sid)

    class FakeRAG:
        def __init__(self, session_id):
            self.session_id = session_id

        async def build_pipeline(self, **kwargs):
            _plant_newer(session, started_at=worker_a.started_at)
            session["rebuild_cancelled"] = False
            return "stale worker success", False

    def flush_ok(*args, **kwargs):
        return main.FlushOutcome.NO_PENDING

    monkeypatch.setattr(main, "_flush_pending_upload", flush_ok)
    monkeypatch.setattr("core.rag_core.RAGSystem", FakeRAG)
    await main._bg_rebuild_task(
        session_id=sid,
        file_name="doc.pdf",
        file_path="doc.pdf",
        embedder_name=None,
        expected_file_hash="samehash",
    )

    current = session.get("build_state")
    assert current is not None
    assert current.build_token == "B" * 32
    assert current.phase == BuildPhase.PREPARING
    assert session.get("pdf_processed") is not True


@pytest.mark.asyncio
async def test_stale_finalize_cancelled_keeps_newer_cancel_request(monkeypatch):
    """Replacement between the identity check and the finalize commit: the
    stale worker must not clear the newer build's cancel request."""
    sid = "reg_finalize_race"
    SessionManager.init_session(sid)
    worker_a = SessionManager.init_build_state("doc.pdf", "samehash", session_id=sid)
    session = SessionManager._get_state(sid)
    session["file_hash"] = "samehash"
    real_finalize = SessionManager.finalize_build_state

    def interleaved_finalize(build, session_id=None):
        _plant_newer(session)
        session["rebuild_cancelled"] = True
        return real_finalize(build, session_id=session_id)

    monkeypatch.setattr(SessionManager, "finalize_build_state", interleaved_finalize)
    monkeypatch.setattr(
        SessionManager,
        "get",
        classmethod(
            lambda cls, key, default=None, session_id=None, create=False: (
                True
                if key == "rebuild_cancelled"
                else cls._get_state(session_id or sid).get(key, default)
            )
        ),
    )
    await main._bg_rebuild_task(
        session_id=sid,
        file_name="doc.pdf",
        file_path="doc.pdf",
        embedder_name=None,
        expected_file_hash="samehash",
        expected_build_token=worker_a.build_token,
    )

    current = session.get("build_state")
    assert current is not None
    assert current.build_token == "B" * 32
    assert current.phase == BuildPhase.PREPARING
    assert session.get("rebuild_cancelled") is True
    assert session.get("is_building_rag") is True


# ---------------------------------------------------------------- F1(v)


class _FakeEmbeddings(Embeddings):
    model = "fake-model"
    model_name = "fake-model"

    def embed_documents(self, texts):
        return [[0.0, 0.0] for _ in texts]

    def embed_query(self, text):
        return [0.0, 0.0]


@pytest.mark.asyncio
async def test_stale_same_file_failure_does_not_roll_back_newer_commit(
    monkeypatch,
):
    import asyncio

    sid = "reg_pipeline_same_file"
    SessionManager.init_session(sid)
    SessionManager.set("file_hash", "oldhash", session_id=sid)
    SessionManager.set("pdf_file_path", "old.pdf", session_id=sid)
    SessionManager.set("last_uploaded_file_name", "old.pdf", session_id=sid)
    monkeypatch.setattr("core.pipeline_builder.compute_file_hash", lambda p: "samehash")

    a_started = asyncio.Event()
    let_a_fail = asyncio.Event()
    builder_a = PipelineBuilder(session_id=sid)
    builder_b = PipelineBuilder(session_id=sid)

    async def a_build_impl(*args, **kwargs):
        a_started.set()
        await let_a_fail.wait()
        raise RuntimeError("stale worker A failed late")

    async def b_build_impl(*args, **kwargs):
        return ("B complete", False)

    monkeypatch.setattr(builder_a, "_build_impl", a_build_impl)
    monkeypatch.setattr(builder_b, "_build_impl", b_build_impl)

    task_a = asyncio.create_task(
        builder_a.build("same.pdf", "same.pdf", _FakeEmbeddings(), file_hash="samehash")
    )
    await a_started.wait()
    await builder_b.build(
        "same.pdf", "same.pdf", _FakeEmbeddings(), file_hash="samehash"
    )

    let_a_fail.set()
    with pytest.raises(RuntimeError, match="stale worker A failed late"):
        await task_a

    assert SessionManager.get("file_hash", session_id=sid) == "samehash"
    assert SessionManager.get("pdf_file_path", session_id=sid) == "same.pdf"
    assert SessionManager.get("last_uploaded_file_name", session_id=sid) == "same.pdf"
    committed = SessionManager.get(_COMMITTED_FILE_KEY, session_id=sid)
    assert committed is not None and committed.file_hash == "samehash"


# ---------------------------------------------------------------- F3


class _FakeEmb:
    model = "model-b"


class _FakeLLM:
    model = "llm-a"


class _FakeRet:
    def __init__(self, tag):
        self.tag = tag
        self.k = None

    def __repr__(self):
        return f"FakeRet({self.tag})"


class _FakeVS:
    def __init__(self, tag):
        self.tag = tag

    def as_retriever(self, **kw):
        return f"RETRIEVER_FROM_{self.tag}"


@pytest.mark.asyncio
async def test_prepare_heals_cached_retrievers_on_embedder_change():
    from core.pipeline_builder import prepare_query_config_or_build

    sid = "reg_prepare_embedder"
    fh = "hash-same-file-reg"
    coord = get_resource_manager()
    await coord.register_retrievers(
        fh, _FakeVS("model-b"), _FakeRet("NEW_BM25"), embedder_key="model-b"
    )
    try:
        SessionManager.set("file_hash", fh, session_id=sid)
        SessionManager.set(
            "active_faiss_retriever", "OLD_MODEL_A_RETRIEVER", session_id=sid
        )
        SessionManager.set(
            "active_bm25_retriever", _FakeRet("OLD_BM25"), session_id=sid
        )
        SessionManager.set("active_retriever_hash", fh, session_id=sid)
        SessionManager.set("embedder", _FakeEmb(), session_id=sid)
        SessionManager.set("embedder_model_name", "model-b", session_id=sid)
        SessionManager.set("last_selected_embedding_model", "model-b", session_id=sid)
        SessionManager.set("llm", _FakeLLM(), session_id=sid)
        SessionManager.set("llm_model_name", "llm-a", session_id=sid)
        SessionManager.set("last_selected_model", "llm-a", session_id=sid)

        cfg = await prepare_query_config_or_build(sid)
        conf = cfg["configurable"]
        assert conf["faiss_retriever"] == "RETRIEVER_FROM_model-b"
        assert repr(conf["bm25_retriever"]) == "FakeRet(NEW_BM25)"
        assert conf.get("retriever_embedder_key") == "model-b"
        assert (
            SessionManager.get("active_retriever_embedder_key", session_id=sid)
            == "model-b"
        )
    finally:
        coord.unpin_retrievers(fh, embedder_key="model-b")


# ---------------------------------------------------------------- F4


def test_generic_get_build_state_returns_copy():
    sid = "reg_get_copy"
    SessionManager.init_build_state("doc.pdf", "hash1", session_id=sid)
    via_get = SessionManager.get("build_state", session_id=sid)
    via_get.phase = BuildPhase.DONE
    via_get.pct = 99

    stored = SessionManager.get_build_state(session_id=sid)
    assert stored is not None
    assert stored.phase == BuildPhase.PREPARING
    assert stored.pct == 0


def test_finalize_forged_token_snapshot_rejected():
    sid = "reg_forged_finalize"
    SessionManager.init_build_state("doc.pdf", "hash1", session_id=sid)
    forged = SessionManager.get("build_state", session_id=sid)
    forged.phase = BuildPhase.DONE
    forged.build_token = "forged-token"
    SessionManager.finalize_build_state(forged, session_id=sid)

    stored = SessionManager.get_build_state(session_id=sid)
    assert stored is not None
    assert stored.phase == BuildPhase.PREPARING
    assert stored.build_token != "forged-token"


def test_generic_set_cannot_resurrect_terminal_build():
    sid = "reg_set_terminal"
    SessionManager.init_build_state("doc.pdf", "hash1", session_id=sid)
    done = SessionManager.get_build_state(session_id=sid)
    assert done is not None
    SessionManager.finalize_build_state(
        complete_build(done, cache_used=True), session_id=sid
    )

    stale = initial_build_state("doc.pdf", "hash1")
    SessionManager.set("build_state", stale, session_id=sid)

    stored = SessionManager.get_build_state(session_id=sid)
    assert stored is not None
    assert stored.phase == BuildPhase.DONE


def test_generic_set_foreign_terminal_snapshot_rejected_over_live_build():
    sid = "reg_set_foreign_terminal"
    SessionManager.init_build_state("doc.pdf", "hash1", session_id=sid)

    foreign = initial_build_state("doc.pdf", "hash1")
    fail_build(foreign, "foreign failure")
    SessionManager.set("build_state", foreign, session_id=sid)

    stored = SessionManager.get_build_state(session_id=sid)
    assert stored is not None
    assert stored.phase == BuildPhase.PREPARING


def test_generic_set_build_state_copies_on_write():
    sid = "reg_set_copy"
    build = initial_build_state("doc.pdf", "hash1")
    SessionManager.set("build_state", build, session_id=sid)
    build.phase = BuildPhase.DONE

    stored = SessionManager.get_build_state(session_id=sid)
    assert stored is not None
    assert stored.phase == BuildPhase.PREPARING


def test_generic_set_none_still_clears_build_state():
    """reset_for_new_file's legitimate clear must keep working."""
    sid = "reg_set_none"
    SessionManager.init_build_state("doc.pdf", "hash1", session_id=sid)
    SessionManager.reset_for_new_file(session_id=sid)
    assert SessionManager.get_build_state(session_id=sid) is None


# ---------------------------------------------------------------- F5


def test_delete_session_bumps_generation_and_recreate_differs():
    sid = "reg_delete_generation"
    SessionManager.init_session(sid)
    g0 = SessionManager.get_session_generation(sid)
    SessionManager.delete_session(sid)
    assert SessionManager.get_session_generation(sid) == g0 + 1
    SessionManager.init_session(sid)
    assert SessionManager.get_session_generation(sid) != g0


def test_reset_all_state_still_bumps_exactly_once_after_delete_bump():
    sid = "reg_reset_generation_once"
    SessionManager.init_session(sid)
    g0 = SessionManager.get_session_generation(sid)
    SessionManager.reset_all_state(sid)
    assert SessionManager.get_session_generation(sid) == g0 + 1
