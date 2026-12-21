"""Document-collection wiring tests (upload flow + doc_list callbacks).

Covers the commit-2 integration on top of the doc_pool state core:
- _process_uploaded_file registers the uploaded document in doc_pool,
- _rollback_pending_upload drops exactly the failed upload's entry,
- on_switch_doc / on_delete_doc callbacks (module-level, SessionManager-first)
  including the active-document delete fallback chain,
- the _bg_rebuild_task success tail marks the pool entry ready.
"""

from __future__ import annotations

import asyncio
import io
import os
import sys
import tempfile
from unittest.mock import AsyncMock, MagicMock, patch

sys.path.insert(
    0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "src"))
)

import src.main as main_module

from core.session import SessionManager
from ui.components.doc_list import on_delete_doc, on_reindex_doc, on_switch_doc


def _make_dummy_pdf() -> bytes:
    import fitz

    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "DOC LIST DUMMY PDF")
    data = doc.tobytes()
    doc.close()
    return data


def _upload(sid: str, name: str = "collection.pdf") -> str:
    """Run the real upload callback against a temp dir; return the file hash."""
    SessionManager.set_session_id(sid)
    SessionManager.init_session(sid)
    pdf_bytes = _make_dummy_pdf()
    uploaded = io.BytesIO(pdf_bytes)
    uploaded.name = name
    uploaded.type = "application/pdf"
    uploaded.size = len(pdf_bytes)
    with (
        tempfile.TemporaryDirectory() as tmp_dir,
        patch("src.main.FilePathConstants.TEMP_DIR", tmp_dir),
        patch("services.monitoring.notification_system.SystemNotifier.success"),
    ):
        main_module._process_uploaded_file(uploaded)
    file_hash = str(SessionManager.get("file_hash", session_id=sid) or "")
    assert file_hash, "upload callback did not commit a file_hash"
    return file_hash


class TestUploadFlowPoolIntegration:
    def test_upload_registers_pool_entry(self):
        sid = "doc-list-upload-sid"
        file_hash = _upload(sid)
        entry = SessionManager.get_doc_entry(file_hash, session_id=sid)
        assert entry is not None
        assert entry["file_name"] == "collection.pdf"
        assert entry["pdf_path"] == SessionManager.get("pdf_file_path", session_id=sid)
        assert entry["total_pages"] == 1
        assert entry["ready"] is False

    def test_rollback_removes_only_expected_entry(self):
        sid = "doc-list-rollback-sid"
        SessionManager.set_session_id(sid)
        SessionManager.init_session(sid)
        SessionManager.set("file_hash", "h-failed", session_id=sid)
        SessionManager.add_doc_to_pool(
            "h-failed", "F.pdf", "/tmp/upload_h-failed.pdf", session_id=sid
        )
        SessionManager.add_doc_to_pool(
            "h-keep", "K.pdf", "/tmp/upload_h-keep.pdf", session_id=sid
        )

        main_module._rollback_pending_upload(sid, expected_file_hash="h-failed")

        assert SessionManager.get_doc_entry("h-failed", session_id=sid) is None
        assert SessionManager.get_doc_entry("h-keep", session_id=sid) is not None

    def test_rollback_skipped_when_newer_upload_owns_session(self):
        sid = "doc-list-rollback-owner-sid"
        SessionManager.set_session_id(sid)
        SessionManager.init_session(sid)
        SessionManager.set("file_hash", "h-new", session_id=sid)
        SessionManager.add_doc_to_pool(
            "h-old", "O.pdf", "/tmp/upload_h-old.pdf", session_id=sid
        )
        SessionManager.add_doc_to_pool(
            "h-new", "N.pdf", "/tmp/upload_h-new.pdf", session_id=sid
        )

        main_module._rollback_pending_upload(sid, expected_file_hash="h-old")

        # The newer upload owns the session: neither entry may be touched.
        assert SessionManager.get_doc_entry("h-old", session_id=sid) is not None
        assert SessionManager.get_doc_entry("h-new", session_id=sid) is not None

    def test_bg_rebuild_success_marks_pool_ready(self):
        sid = "doc-list-rebuild-sid"
        SessionManager.set_session_id(sid)
        SessionManager.init_session(sid)
        SessionManager.set("file_hash", "h-ready", session_id=sid)
        SessionManager.add_doc_to_pool(
            "h-ready",
            "R.pdf",
            "/tmp/upload_h-ready.pdf",
            total_pages=2,
            ready=False,
            session_id=sid,
        )

        with (
            patch(
                "core.model_loader.ModelManager.get_embedder",
                new=AsyncMock(return_value=MagicMock()),
            ),
            patch(
                "core.rag_core.RAGSystem.build_pipeline",
                new=AsyncMock(return_value=("Build complete", False)),
            ),
        ):
            asyncio.run(
                main_module._bg_rebuild_task(
                    session_id=sid,
                    file_path="/tmp/upload_h-ready.pdf",
                    file_name="R.pdf",
                    embedder_name="test-embedder",
                )
            )

        entry = SessionManager.get_doc_entry("h-ready", session_id=sid)
        assert entry is not None
        assert entry["ready"] is True
        assert SessionManager.get("pdf_processed", session_id=sid) is True


class TestDocListCallbacks:
    def _seed(self, sid: str) -> None:
        SessionManager.set_session_id(sid)
        SessionManager.init_session(sid)

    def test_on_switch_doc_activates_entry_and_resets_conversation(self):
        sid = "doc-list-switch-sid"
        self._seed(sid)
        SessionManager.add_doc_to_pool(
            "h-b",
            "B.pdf",
            "/tmp/upload_h-b.pdf",
            total_pages=5,
            ready=True,
            session_id=sid,
        )
        SessionManager.set(
            "file_hash", "h-a", session_id=sid, pdf_file_path="/tmp/upload_h-a.pdf"
        )
        SessionManager.add_message("user", "old question", session_id=sid)

        on_switch_doc("h-b")

        assert SessionManager.get("file_hash", session_id=sid) == "h-b"
        assert SessionManager.get("pdf_file_path", session_id=sid) == (
            "/tmp/upload_h-b.pdf"
        )
        assert SessionManager.get("total_pages", session_id=sid) == 5
        assert SessionManager.get("pdf_processed", session_id=sid) is True
        assert SessionManager.get_messages(sid) == []

    def test_on_switch_doc_missing_entry_is_noop(self):
        sid = "doc-list-switch-missing-sid"
        self._seed(sid)
        SessionManager.set("file_hash", "h-a", session_id=sid)
        SessionManager.add_message("user", "keep", session_id=sid)

        on_switch_doc("ghost")

        assert SessionManager.get("file_hash", session_id=sid) == "h-a"
        assert any(m.get("content") == "keep" for m in SessionManager.get_messages(sid))

    def test_on_delete_doc_inactive_removes_entry_and_schedules_unregister(self):
        sid = "doc-list-delete-inactive-sid"
        self._seed(sid)
        SessionManager.add_doc_to_pool(
            "h-active", "A.pdf", "/tmp/upload_h-active.pdf", ready=True, session_id=sid
        )
        SessionManager.add_doc_to_pool(
            "h-other", "O.pdf", "/tmp/upload_h-other.pdf", ready=True, session_id=sid
        )
        SessionManager.set("file_hash", "h-active", session_id=sid)

        mock_rm = MagicMock()
        with (
            patch("core.resource_manager.get_resource_manager", return_value=mock_rm),
            patch("common.utils.run_in_background_worker") as mock_worker,
        ):
            on_delete_doc("h-other")

        assert SessionManager.get_doc_entry("h-other", session_id=sid) is None
        assert SessionManager.get_doc_entry("h-active", session_id=sid) is not None
        # Active pointer untouched for an inactive delete.
        assert SessionManager.get("file_hash", session_id=sid) == "h-active"
        mock_rm.unregister_retrievers.assert_called_once_with("h-other")
        mock_worker.assert_called_once()

    def test_on_delete_doc_active_falls_back_to_ready_entry(self):
        sid = "doc-list-delete-fallback-sid"
        self._seed(sid)
        SessionManager.add_doc_to_pool(
            "h-active", "A.pdf", "/tmp/upload_h-active.pdf", ready=True, session_id=sid
        )
        SessionManager.add_doc_to_pool(
            "h-ready", "R.pdf", "/tmp/upload_h-ready.pdf", ready=True, session_id=sid
        )
        SessionManager.add_doc_to_pool(
            "h-pending",
            "P.pdf",
            "/tmp/upload_h-pending.pdf",
            ready=False,
            session_id=sid,
        )
        SessionManager.set("file_hash", "h-active", session_id=sid)

        with (
            patch("core.resource_manager.get_resource_manager"),
            patch("common.utils.run_in_background_worker"),
        ):
            on_delete_doc("h-active")

        # Ready entries are preferred over the pending one.
        assert SessionManager.get("file_hash", session_id=sid) == "h-ready"

    def test_on_delete_doc_active_no_remaining_resets_session(self):
        sid = "doc-list-delete-last-sid"
        self._seed(sid)
        SessionManager.add_doc_to_pool(
            "h-only", "O.pdf", "/tmp/upload_h-only.pdf", ready=True, session_id=sid
        )
        SessionManager.set(
            "file_hash",
            "h-only",
            session_id=sid,
            pdf_file_path="/tmp/upload_h-only.pdf",
        )

        with (
            patch("core.resource_manager.get_resource_manager"),
            patch("common.utils.run_in_background_worker"),
        ):
            on_delete_doc("h-only")

        assert SessionManager.get("file_hash", session_id=sid) is None
        assert SessionManager.get_doc_pool(session_id=sid) == []


class TestDocReindex:
    """on_reindex_doc callback + reindex button rendering (active ready only)."""

    def _seed(self, sid: str) -> None:
        SessionManager.set_session_id(sid)
        SessionManager.init_session(sid)

    def test_on_reindex_doc_purges_cache_and_requests_rebuild(self):
        sid = "doc-list-reindex-sid"
        self._seed(sid)
        SessionManager.set("file_hash", "h-active", session_id=sid)

        with (
            patch("cache.vector_cache.purge_vector_cache") as purge,
            patch("ui.components.doc_analysis.actions.on_retry") as retry,
        ):
            on_reindex_doc("h-active")

        purge.assert_called_once_with("h-active")
        retry.assert_called_once_with(sid)

    def test_on_reindex_doc_refuses_non_active_hash(self):
        sid = "doc-list-reindex-stale-sid"
        self._seed(sid)
        SessionManager.set("file_hash", "h-new", session_id=sid)

        with (
            patch("cache.vector_cache.purge_vector_cache") as purge,
            patch("ui.components.doc_analysis.actions.on_retry") as retry,
        ):
            on_reindex_doc("h-old")

        purge.assert_not_called()
        retry.assert_not_called()

    def test_render_shows_reindex_only_for_active_ready_entry(self):
        import ui.components.doc_list as doc_list_mod

        sid = "doc-list-reindex-render-sid"
        self._seed(sid)
        SessionManager.add_doc_to_pool(
            "h-active", "A.pdf", "/tmp/upload_h-a.pdf", ready=True, session_id=sid
        )
        SessionManager.add_doc_to_pool(
            "h-idle", "I.pdf", "/tmp/upload_h-i.pdf", ready=True, session_id=sid
        )
        SessionManager.add_doc_to_pool(
            "h-pending", "P.pdf", "/tmp/upload_h-p.pdf", ready=False, session_id=sid
        )
        SessionManager.set("file_hash", "h-active", session_id=sid)

        st_mock = MagicMock()
        cols = [MagicMock() for _ in range(3)]
        st_mock.columns.return_value = cols
        with patch.object(doc_list_mod, "st", st_mock):
            doc_list_mod.render_doc_list()

        calls = [c for col in cols for c in col.button.call_args_list]
        reindex = [
            c for c in calls if c.kwargs.get("on_click") is doc_list_mod.on_reindex_doc
        ]
        switch = [
            c for c in calls if c.kwargs.get("on_click") is doc_list_mod.on_switch_doc
        ]
        # Only the active ready entry gets a reindex button; the idle and
        # pending entries keep the switch button.
        assert len(reindex) == 1
        assert reindex[0].kwargs["args"] == ("h-active",)
        assert reindex[0].kwargs["help"] == doc_list_mod.t("doc_reindex_help")
        assert len(switch) == 2
        assert {c.kwargs["args"][0] for c in switch} == {"h-idle", "h-pending"}
