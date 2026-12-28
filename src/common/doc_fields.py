"""Dual-format document field extraction — the single owner for ``src/``.

LangChain ``Document`` payloads expose ``page_content``/``metadata`` as
attributes; persisted/snapshot payloads carry the same fields as dict keys.
Every reader used to hand-copy the dual-format dance and drift:

- three ``page_content`` copies were consolidated in ``1b4bfdb`` (two in
  chat_references.py, one in reference_plan.py) and three ``get_doc_metadata``
  copies at D2;
- a ``getattr``-only survivor in ``streaming._docs_have_coords`` (fixed in
  ``4b47174``) silently read ``{}`` for dict payloads, so a persisted dict
  document with coordinates never counted as a finalize cache hit;
- after the owners landed in ``src/ui/components/common.py``, more copies
  survived outside ``src/ui`` (api/_deps._doc_to_source, core/graph/
  _grade_verify memo key + rerank engine + safe score, core/graph/
  _speculative_gen fingerprint, common/utils doc_stable_id + highlight
  paths, core/document_processor loader chunks) — the owner lived in
  ``ui/`` and core/api cannot import from ``ui/``, so those copies could
  never delegate and kept drifting independently.

This module is the only place in ``src/`` that reads ``page_content``/
``metadata`` off a document-or-dict payload. ``ui.components.common``
re-exports the names for existing UI callers. Malformed payloads degrade to
``""``/``{}`` at this boundary so consumers never re-guard the read.
Gate: ``tests/unit/test_doc_field_extraction_gate.py`` (repo-wide scan with
a reasoned allowlist for non-document payloads such as stream events).
"""

from __future__ import annotations


def get_doc_metadata(doc: object) -> dict:
    """Extract the ``metadata`` mapping from a document-like object.

    Handles both attribute-style (LangChain ``Document``) and
    mapping-style payloads. Returns ``{}`` when nothing usable is found.
    """
    if hasattr(doc, "metadata"):
        meta = doc.metadata
        return meta if isinstance(meta, dict) else {}
    if isinstance(doc, dict):
        meta = doc.get("metadata")
        return meta if isinstance(meta, dict) else {}
    return {}


def doc_page_text(doc: object) -> str:
    """Extract the ``page_content`` body from a document-or-dict payload.

    Returns ``""`` for missing/non-string content so consumers never
    re-guard the dual-format read.
    """
    content = getattr(doc, "page_content", None)
    if content is None and isinstance(doc, dict):
        content = doc.get("page_content")
    return content if isinstance(content, str) else ""
