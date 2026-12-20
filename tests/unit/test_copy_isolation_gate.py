"""Keep stored/shared objects copy-isolated at every exit boundary.

The same aliasing mistake recurred wherever state left its owner: build-state
accessors returned the live SSoT object (``966b4c2``), ``get_messages``
shallow-copied the list but aliased each message dict (``a38063b``), and the
rerankers tagged pool-shared caller Documents in place (``f0aae60``, also
``7c7d7d4``/``ac54fba`` for session/pool copies). Each fix copied at the one
exit that was noticed; the next accessor or tagging site reintroduced the
leak because nothing pinned the copy contract structurally.

This gate pins the contract per exit: SessionManager accessors return
``_copy_value``/``copy.copy``/per-dict copies, and every rerank entry point
copies documents via ``_copy_document`` before any metadata write (or
delegates to a path that does).
"""

from __future__ import annotations

import ast
import pathlib
import textwrap

_SRC_ROOT = pathlib.Path(__file__).resolve().parents[2] / "src"
_MANAGER = "core/session/manager.py"
_RERANKER = "core/async_reranker.py"


def _all_segments(source: str, name: str) -> list[str]:
    """Return source segments for every top-level/nested function ``name``."""
    tree = ast.parse(source)
    segments: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
            node.name == name
        ):
            segment = ast.get_source_segment(source, node)
            if segment:
                segments.append(segment)
    return segments


def _segment(source: str, name: str) -> str:
    segments = _all_segments(source, name)
    return segments[0] if segments else ""


def _copies_before_tagging(segment: str) -> bool:
    """A metadata write must be preceded by a ``_copy_document`` copy."""
    copy_at = segment.find("_copy_document(")
    if copy_at < 0:
        return False
    write_at = segment.find(".metadata[")
    return write_at < 0 or copy_at < write_at


def test_session_accessors_return_copies_not_stored_state() -> None:
    source = (_SRC_ROOT / _MANAGER).read_text(encoding="utf-8")
    expectations = {
        # Central read path copies through _copy_value (966b4c2 contract).
        "get": "_copy_value(state[key])",
        # Message dicts (and their plain values) are copied per item (a38063b).
        "get_messages": "dict(message)",
        "get_build_state": "copy.copy(build)",
        "init_build_state": "copy.copy(build)",
        "update_build_state": "copy.copy(build)",
        "finalize_build_state": "copy.copy(stored)",
        # doc_pool entries leave the owner as per-entry copies (multi-doc
        # collection read surface); a live dict would let UI callers rewrite
        # the SSoT pool outside the lock.
        "get_doc_pool": "dict(entry)",
    }
    for name, token in expectations.items():
        body = _segment(source, name)
        assert token in body, (
            f"SessionManager.{name} must return a copy ({token}); returning "
            "stored state lets callers rewrite it outside the lock"
        )


def test_rerank_entry_points_copy_documents_before_tagging() -> None:
    source = (_SRC_ROOT / _RERANKER).read_text(encoding="utf-8")
    # Semantic rerank copies its input list before tagging scores onto it.
    semantic = _segment(source, "rerank")
    assert _copies_before_tagging(semantic), (
        "AsyncSemanticReranker.rerank must _copy_document inputs before "
        "tagging (f0aae60)"
    )
    # Cross-encoder tagging helper copies before writing rerank_score.
    tagger = _segment(source, "_rank_and_tag")
    assert _copies_before_tagging(tagger), (
        "_rank_and_tag must _copy_document before writing rerank_score (f0aae60)"
    )
    # Every rerank entry point either copies before tagging or delegates to
    # a path that does (_rank_and_tag / the semantic fallback rerank).
    for body in _all_segments(source, "rerank"):
        assert _copies_before_tagging(body) or "_rank_and_tag(" in body, (
            "a rerank entry point tags caller Documents without copying or "
            "delegating to _rank_and_tag (f0aae60)"
        )


def test_gate_rejects_the_pre_fix_exits() -> None:
    """Each reconstructed past leak must fail its matching check."""
    # Pre-a38063b: get() copied the list, message dicts stayed aliased.
    old_messages = textwrap.dedent(
        """
        def get_messages(cls, session_id=None):
            return cls.get("messages", [], session_id=session_id)
        """
    )
    assert "dict(message)" not in _segment(old_messages, "get_messages")
    # Pre-966b4c2: init returned the live stored BuildState.
    old_init = textwrap.dedent(
        """
        def init_build_state(cls, file_name, file_hash=""):
            build = initial_build_state(file_name, file_hash)
            st["build_state"] = build
            return build
        """
    )
    assert "copy.copy(build)" not in _segment(old_init, "init_build_state")
    # Pre-f0aae60: reranker tagged the caller's Documents in place.
    old_tagger = textwrap.dedent(
        """
        def _rank_and_tag(pairs, top_k):
            ranked = sorted(pairs, key=lambda item: item[1], reverse=True)[:top_k]
            ranked_docs = [doc for doc, _ in ranked]
            for doc, score in zip(ranked_docs, ranked_scores):
                doc.metadata["rerank_score"] = score
            return ranked_docs, ranked_scores
        """
    )
    assert not _copies_before_tagging(_segment(old_tagger, "_rank_and_tag"))
