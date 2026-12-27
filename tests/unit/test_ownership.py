"""Unit tests for ownership-registry sweep logic.

Extracted from ``tests/integration/test_ownership_hardening.py``. These assert
the in-memory ownership registries (``_session_owners`` / ``_file_owners`` in
``src/api/api_server.py``) are purged correctly by ``_sweep_stale_owners``.
They call the function directly (no ASGITransport / HTTP client), so they are
true unit tests with no model or network dependency.
"""

import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import src.api.api_server as api

from api import _deps as deps

# Registry isolation is owned by tests/unit/conftest.py
# (_clear_ownership_registries_per_test) so every test file — not just this
# one — starts from empty registries. Do not re-add a local fixture.


def test_stale_session_owner_swept():
    """TTL 을 초과한 세션 소유권 항목은 _sweep_stale_owners 로 제거되어야 합니다."""
    api._session_owners["ghost-session"] = ("user-x", time.time() - 10 * 24 * 3600)
    api._sweep_stale_owners()
    assert "ghost-session" not in api._session_owners


def test_stale_file_owner_swept():
    """디스크에 존재하지 않는 파일 소유권 항목은 _sweep_stale_owners 로 제거되어야 합니다."""
    api._file_owners["b" * 64] = ("user-x", time.time(), frozenset({"user-x"}))
    api._sweep_stale_owners()
    assert "b" * 64 not in api._file_owners


def test_second_user_cannot_access_claimed_session():
    """타인이 점유(claim)한 세션에 다른 사용자가 접근하면 403 이어야 합니다 (fail-closed)."""
    from fastapi import HTTPException

    api._session_owners.clear()
    session_id = "claimed-session"
    # user-a 가 최초로 세션 소유권을 점유
    api._bind_session_owner(session_id, "user-a")
    # user-b 가 동일 세션에 접근 시도 → 403
    with pytest.raises(HTTPException) as exc_info:
        api._authorize_session(session_id, "user-b")
    assert exc_info.value.status_code == 403


def test_authorize_never_claims_an_unbound_session():
    """Authorization is read-only: a rejected request must not reserve the id."""
    api._session_owners.clear()
    session_id = "fresh-session"

    api._authorize_session(session_id, "user-a")
    assert session_id not in api._session_owners

    # Only the explicit claim writes the binding.
    api._bind_session_owner(session_id, "user-a")
    assert api._session_owners[session_id][0] == "user-a"


def test_header_body_session_mismatch_rejected():
    """헤더 세션과 본문 세션이 다르면 400 이어야 합니다 (세션 혼선 방지)."""
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as exc_info:
        api._reject_session_mismatch("header-sid", "body-sid")
    assert exc_info.value.status_code == 400


def test_header_body_session_match_or_absent_allowed():
    """헤더=본문 일치 또는 헤더 미지정(default)은 허용됩니다."""
    api._reject_session_mismatch("same-sid", "same-sid")
    api._reject_session_mismatch("default", "body-sid")


def test_second_uploader_of_identical_bytes_can_serve_the_file():
    """Content-addressed bytes belong to every user who uploaded them."""
    from fastapi import HTTPException

    api._file_owners.clear()
    file_hash = "d" * 64
    api._bind_file_owner(file_hash, "user-a")
    api._bind_file_owner(file_hash, "user-b")

    api._require_file_owner(file_hash, "user-a")
    api._require_file_owner(file_hash, "user-b")
    with pytest.raises(HTTPException) as exc_info:
        api._require_file_owner(file_hash, "user-c")
    assert exc_info.value.status_code == 403


def test_reupload_refreshes_ownership_for_every_uploader(tmp_path: Path) -> None:
    """A fresh upload keeps all uploaders able to serve the retained PDF."""
    file_hash = "e" * 64
    (tmp_path / f"{file_hash}.pdf").write_bytes(b"%PDF-1.4 identical bytes")
    server = SimpleNamespace(PDF_STORAGE_DIR=str(tmp_path))
    first_upload = time.time() - 31 * 24 * 3600

    deps._file_owners.clear()
    with patch.object(deps.time, "time", return_value=first_upload):
        deps._bind_file_owner(file_hash, "user-a")
    deps._bind_file_owner(file_hash, "user-b")

    with patch.object(deps, "_app_server_module", return_value=server):
        deps._sweep_stale_owners()

    deps._require_file_owner(file_hash, "user-a")
    deps._require_file_owner(file_hash, "user-b")
