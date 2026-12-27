"""Upload/build lifecycle branches must not wipe session doc identity or cancel.

Three instances of the same class shipped on 2026-12-19 and none had a
committed test (all verified with manual interrogate probes):

- ``aa48df1``: the failure rollback restored the empty first-build baseline
  (``_CommittedFile(None, ...)``), wiping file_hash/name/path and deleting
  the just-uploaded document so the ERROR panel, Retry CTA, and viewer all
  disappeared.
- ``431683c``: ``_bg_rebuild_task``'s same-file reuse branch unconditionally
  set ``rebuild_cancelled=False``, so a cancel clicked during the defer/flush
  window was discarded and the build completed anyway.
- ``f3275fc``: the API upload published the doc identity only after the
  build; with ``aa48df1``'s retention the rejected upload left
  ``pdf_file_path`` set without ``pdf_library_path``, so session cleanup
  deleted a content-addressed library file shared with another owner
  (pinned in tests/integration/test_pdf_library_retention.py).

These tests pin the two in-process surfaces: a first-build failure keeps the
uploaded identity, and a cancel that lands before the reuse branch survives
to the checkpoint so the build finalizes CANCELLED, not DONE.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

import main
from core.build_state import BuildPhase
from core.model_loader import ModelManager
from core.pipeline_builder import PipelineBuilder
from core.session import SessionManager


@pytest.fixture(autouse=True)
def _clean_sessions():
    SessionManager.reset()
    yield
    SessionManager.reset()


@pytest.mark.asyncio
async def test_first_build_failure_keeps_uploaded_identity(monkeypatch) -> None:
    """A first-build failure must not wipe the just-uploaded doc identity."""
    sid = "identity_first_build_fail"
    SessionManager.init_session(sid)
    SessionManager.set("last_uploaded_file_name", "doc.pdf", session_id=sid)
    SessionManager.set("file_hash", "hash1", session_id=sid)
    SessionManager.set("pdf_file_path", "doc.pdf", session_id=sid)

    async def boom(self, *args, **kwargs):
        raise RuntimeError("build exploded")

    monkeypatch.setattr(PipelineBuilder, "_build_impl", boom)
    builder = PipelineBuilder(session_id=sid)
    with pytest.raises(RuntimeError):
        await builder.build(
            file_path="doc.pdf",
            file_name="doc.pdf",
            embedder=MagicMock(),
            file_hash="hash1",
        )

    # The speculative commit installed these before _build_impl; the rollback
    # must keep them so the ERROR panel, Retry CTA, and viewer survive.
    assert SessionManager.get("file_hash", session_id=sid) == "hash1"
    assert SessionManager.get("pdf_file_path", session_id=sid) == "doc.pdf"
    assert SessionManager.get("last_uploaded_file_name", session_id=sid) == "doc.pdf"


@pytest.mark.asyncio
async def test_reuse_branch_preserves_cancel_landed_before_it(
    monkeypatch,
) -> None:
    """A cancel during the defer/flush window must finalize CANCELLED, not DONE."""
    sid = "identity_reuse_cancel"
    SessionManager.init_session(sid)
    build = SessionManager.init_build_state("doc.pdf", "samehash", session_id=sid)
    # Cancel clicked while the worker was still in the defer/flush window:
    # the same-file reuse branch must not clear the flag.
    SessionManager.set("rebuild_cancelled", True, session_id=sid)

    monkeypatch.setattr(
        main, "_flush_pending_upload", lambda *a, **k: main.FlushOutcome.PERSISTED
    )

    async def fake_get_embedder(*args, **kwargs):
        return MagicMock()

    monkeypatch.setattr(ModelManager, "get_embedder", fake_get_embedder)

    build_pipeline = AsyncMock(return_value=("should not build", False))
    fake_rag = MagicMock()
    fake_rag.return_value.build_pipeline = build_pipeline
    monkeypatch.setattr("core.rag_core.RAGSystem", fake_rag)

    await main._bg_rebuild_task(
        session_id=sid,
        file_path="doc.pdf",
        file_name="doc.pdf",
        embedder_name=None,
        expected_file_hash="samehash",
        expected_build_token=build.build_token,
    )

    current = SessionManager.get_build_state(session_id=sid)
    assert current is not None
    assert current.phase is BuildPhase.CANCELLED
    # The cancel checkpoint consumed the flag; the build never ran.
    assert SessionManager.get("rebuild_cancelled", False, session_id=sid) is False
    build_pipeline.assert_not_awaited()
