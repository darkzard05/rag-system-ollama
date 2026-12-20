"""doc_pool (session document collection) state-core tests.

Pins the multi-document management SSoT contract added for the collection
scope: upsert ordering, copy isolation on every exit, ready marking,
activate_doc pointer switching (with conversation reset semantics), and the
get_all_pdf_paths extension that protects pooled (inactive) files from the
orphan sweeper / previous-upload cleanup.
"""

from __future__ import annotations

import pytest

from core.session import SessionManager

SID = "doc-pool-sid"


def _add(hash_: str, name: str, *, ready: bool = False, pages: int | None = None):
    return SessionManager.add_doc_to_pool(
        hash_,
        name,
        f"/tmp/upload_{hash_}.pdf",
        total_pages=pages,
        ready=ready,
        session_id=SID,
    )


class TestDocPoolCrud:
    def test_add_appends_in_insertion_order(self):
        _add("hash-a", "A.pdf")
        _add("hash-b", "B.pdf")
        pool = SessionManager.get_doc_pool(session_id=SID)
        assert [entry["file_hash"] for entry in pool] == ["hash-a", "hash-b"]
        assert pool[0]["file_name"] == "A.pdf"
        assert pool[0]["pdf_path"] == "/tmp/upload_hash-a.pdf"
        assert pool[0]["ready"] is False
        assert pool[0]["total_pages"] is None

    def test_upsert_updates_fields_and_preserves_position(self):
        _add("hash-a", "A.pdf")
        _add("hash-b", "B.pdf")
        _add("hash-a", "A-renamed.pdf", ready=True, pages=7)
        pool = SessionManager.get_doc_pool(session_id=SID)
        assert [entry["file_hash"] for entry in pool] == ["hash-a", "hash-b"]
        assert pool[0]["file_name"] == "A-renamed.pdf"
        assert pool[0]["ready"] is True
        assert pool[0]["total_pages"] == 7

    def test_invalid_identity_raises(self):
        with pytest.raises(ValueError, match="file_hash"):
            SessionManager.add_doc_to_pool("", "A.pdf", "/tmp/a.pdf", session_id=SID)
        with pytest.raises(ValueError, match="pdf_path"):
            SessionManager.add_doc_to_pool("hash-a", "A.pdf", "  ", session_id=SID)

    def test_read_exit_returns_copies(self):
        _add("hash-a", "A.pdf")
        pool = SessionManager.get_doc_pool(session_id=SID)
        pool[0]["file_name"] = "mutated"
        pool.append({"file_hash": "fake"})
        entry = SessionManager.get_doc_entry("hash-a", session_id=SID)
        assert entry is not None
        entry["ready"] = True
        # The stored SSoT entry is untouched by caller mutation.
        stored = SessionManager.get_doc_entry("hash-a", session_id=SID)
        assert stored is not None
        assert stored["file_name"] == "A.pdf"
        assert stored["ready"] is False
        assert [
            e["file_hash"] for e in SessionManager.get_doc_pool(session_id=SID)
        ] == ["hash-a"]

    def test_remove_existing_and_missing(self):
        _add("hash-a", "A.pdf")
        assert SessionManager.remove_doc_from_pool("hash-a", session_id=SID) is True
        assert SessionManager.remove_doc_from_pool("hash-a", session_id=SID) is False
        assert SessionManager.get_doc_pool(session_id=SID) == []

    def test_mark_ready(self):
        _add("hash-a", "A.pdf")
        assert (
            SessionManager.mark_doc_pool_ready("hash-a", total_pages=3, session_id=SID)
            is True
        )
        entry = SessionManager.get_doc_entry("hash-a", session_id=SID)
        assert entry is not None
        assert entry["ready"] is True
        assert entry["total_pages"] == 3
        assert SessionManager.mark_doc_pool_ready("missing", session_id=SID) is False

    def test_reads_on_unknown_session_are_empty(self):
        assert SessionManager.get_doc_pool(session_id="no-such-session") == []
        assert SessionManager.get_doc_entry("x", session_id="no-such-session") is None
        assert (
            SessionManager.mark_doc_pool_ready("x", session_id="no-such-session")
            is False
        )
        assert (
            SessionManager.remove_doc_from_pool("x", session_id="no-such-session")
            is False
        )


class TestActivateDoc:
    def test_missing_entry_returns_false_and_leaves_state_untouched(self):
        SessionManager.add_message("user", "hello", session_id=SID)
        assert SessionManager.activate_doc("ghost", session_id=SID) is False
        # No reset happened: the conversation survives a failed activation.
        assert any(
            m.get("content") == "hello" for m in SessionManager.get_messages(SID)
        )

    def test_already_active_document_is_a_noop(self):
        SessionManager.add_doc_to_pool(
            "hash-a", "A.pdf", "/tmp/upload_hash-a.pdf", session_id=SID
        )
        SessionManager.set("file_hash", "hash-a", session_id=SID)
        SessionManager.add_message("user", "keep me", session_id=SID)
        assert SessionManager.activate_doc("hash-a", session_id=SID) is True
        assert any(
            m.get("content") == "keep me" for m in SessionManager.get_messages(SID)
        )

    def test_activate_ready_entry_switches_pointers_and_resets_conversation(self):
        SessionManager.add_doc_to_pool(
            "hash-a", "A.pdf", "/tmp/upload_hash-a.pdf", session_id=SID
        )
        SessionManager.add_doc_to_pool(
            "hash-b",
            "B.pdf",
            "/tmp/upload_hash-b.pdf",
            total_pages=9,
            ready=True,
            session_id=SID,
        )
        # Old active document state that must not leak into the target.
        SessionManager.set(
            "file_hash",
            "hash-a",
            session_id=SID,
            pdf_file_path="/tmp/upload_hash-a.pdf",
            last_uploaded_file_name="A.pdf",
            pdf_processed=True,
            total_pages=4,
            total_pages_file_hash="hash-a",
        )
        SessionManager.set("active_retriever_hash", "hash-a", session_id=SID)
        SessionManager.set("active_retriever_store_id", "store-a", session_id=SID)
        SessionManager.add_message("user", "old doc question", session_id=SID)

        assert SessionManager.activate_doc("hash-b", session_id=SID) is True

        assert SessionManager.get("file_hash", session_id=SID) == "hash-b"
        assert SessionManager.get("pdf_file_path", session_id=SID) == (
            "/tmp/upload_hash-b.pdf"
        )
        assert SessionManager.get("last_uploaded_file_name", session_id=SID) == "B.pdf"
        assert SessionManager.get("total_pages", session_id=SID) == 9
        assert SessionManager.get("total_pages_file_hash", session_id=SID) == "hash-b"
        assert SessionManager.get("pdf_processed", session_id=SID) is True
        assert SessionManager.get("needs_rag_rebuild", session_id=SID) is False
        # Conversation and stale retriever identity keys are cleared.
        assert SessionManager.get_messages(SID) == []
        assert SessionManager.get("active_retriever_hash", session_id=SID) is None
        assert SessionManager.get("active_retriever_store_id", session_id=SID) is None

    def test_activate_unready_entry_arms_rebuild_dispatch(self):
        SessionManager.add_doc_to_pool(
            "hash-a", "A.pdf", "/tmp/upload_hash-a.pdf", session_id=SID
        )
        SessionManager.add_doc_to_pool(
            "hash-b", "B.pdf", "/tmp/upload_hash-b.pdf", session_id=SID
        )
        SessionManager.set("file_hash", "hash-a", session_id=SID)

        assert SessionManager.activate_doc("hash-b", session_id=SID) is True
        assert SessionManager.get("pdf_processed", session_id=SID) is False
        assert SessionManager.get("needs_rag_rebuild", session_id=SID) is True
        assert SessionManager.get("total_pages", session_id=SID) is None
        assert SessionManager.get("total_pages_file_hash", session_id=SID) is None


class TestGetAllPdfPathsIncludesPool:
    def test_pooled_inactive_paths_are_referenced(self):
        SessionManager.add_doc_to_pool(
            "hash-a", "A.pdf", "/tmp/upload_hash-a.pdf", session_id=SID
        )
        SessionManager.add_doc_to_pool(
            "hash-b", "B.pdf", "/tmp/upload_hash-b.pdf", session_id=SID
        )
        SessionManager.set(
            "file_hash",
            "hash-a",
            session_id=SID,
            pdf_file_path="/tmp/upload_hash-a.pdf",
        )
        paths = SessionManager.get_all_pdf_paths()
        # The inactive pooled document must be protected from orphan sweeps.
        assert "/tmp/upload_hash-b.pdf" in paths
        assert "/tmp/upload_hash-a.pdf" in paths

    def test_pool_survives_session_without_active_path(self):
        SessionManager.add_doc_to_pool(
            "hash-c", "C.pdf", "/tmp/upload_hash-c.pdf", session_id=SID
        )
        assert "/tmp/upload_hash-c.pdf" in SessionManager.get_all_pdf_paths()
