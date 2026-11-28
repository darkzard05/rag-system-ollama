"""PDF annotation snapshot contract shared by chat and viewer.

A dict payload is scoped to its file hash, a legacy list is accepted as-is,
and anything else resolves to no annotations.
"""

from __future__ import annotations

from core.session import SessionManager
from ui.components.chat import _current_page_annotations

SID = "pdf-annotation-resolution-test"
ANNOTATION = {"page": 1, "x": 0, "y": 0, "width": 10, "height": 5, "color": "red"}


def _setup(payload: object) -> list[dict]:
    SessionManager.reset_all_state(SID)
    SessionManager.set("file_hash", "hash-A", session_id=SID)
    SessionManager.set("current_page", 1, session_id=SID)
    SessionManager.set("pdf_annotations", payload, session_id=SID)
    return _current_page_annotations(SID)


def test_matching_file_hash_keeps_annotations():
    assert _setup({"file_hash": "hash-A", "annotations": [ANNOTATION]}) == [
        {**ANNOTATION, "page": 1}
    ]


def test_mismatched_file_hash_drops_annotations():
    assert _setup({"file_hash": "hash-B", "annotations": [ANNOTATION]}) == []


def test_legacy_list_payload_is_accepted():
    assert _setup([ANNOTATION]) == [{**ANNOTATION, "page": 1}]


def test_non_list_annotation_payload_is_empty():
    assert _setup({"file_hash": "hash-A", "annotations": "not-a-list"}) == []
    assert _setup("not-a-list") == []
