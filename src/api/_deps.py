"""
API 레이어 공통 의존성/헬퍼 모듈.

api_server / routes_chat / routes_docs 가 공유하는 인증·소유권·세션 컨텍스트
헬퍼와 전역 상태를 보유합니다. 라우트 모듈이 api_server 를 모듈 수준에서
import 하면 순환 참조가 되므로, api_server 의 네임스페이스 바인딩을 읽어야 하는
경우(테스트의 ``patch("src.api.api_server.X")`` 호환 포함)는
``_app_server_module()`` 지연 조회를 사용합니다.
"""

import logging
import sys
import threading
import time
from pathlib import Path
from typing import Any

from fastapi import Depends, Header, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from api.sse_helpers import json_safe_value
from common.utils import doc_stable_id, strict_page_int
from core.document_processor import compute_file_hash
from security.auth_system import AuthenticationManager

logger = logging.getLogger(__name__)

# --- 보안 및 인증 설정 (api_server/login/admin 과 공유되는 단일 인스턴스) ---
auth_scheme = HTTPBearer()
auth_manager = AuthenticationManager()

# --- 세션/파일 소유권 레지스트리 ---
# session_id -> (소유 user_id, 바인딩 시각 epoch, 바인딩 시점 세션 세대).
# 세대는 퇴출/삭제 시 전진하므로, 세션이 사라진 낡은 예약을 새 세대와
# 구분할 수 있다 (round-2 interrogate pin).
# file_hash -> (첫 업로더, 바인딩 시각 epoch, 동일 바이트를 업로드한 사용자 집합).
# 파일은 내용 주소이므로 같은 해시를 올린 모든 사용자가 같은 파일을 볼 수 있다.
_OWNER_TTL_SECONDS = 7 * 24 * 3600
# PDF 라이브러리 보존 기간: 세션 정리와 분리되어 오래된 업로드 파일을 수거
_PDF_RETENTION_DAYS = 30

# 입력 경계 (MAX_PDF_SIZE_BYTES 는 api_server 에 정의 — 테스트가 해당 네임스페이스를 패치)
MAX_QUERY_LENGTH = 4000
MAX_SESSION_ID_LENGTH = 64
# 스캔 폴백 상한: 캐시 미스 요청당 전수 해시 연산(DoS 앰프) 방지
_PDF_SCAN_FALLBACK_LIMIT = 200

_session_owners: dict[str, tuple[str, float, int]] = {}
_FileOwnerEntry = tuple[str, float, frozenset[str]]
_file_owners: dict[str, _FileOwnerEntry] = {}
#: In-flight file binds (round-15 pin): upload binds ownership BEFORE the
#: file is persisted (TOCTOU order), so the sweeper must skip hashes with a
#: pending bind instead of treating the not-yet-landed file as stale.
#: Refcounted per hash; cleared after persist or on rollback.
_pending_file_binds: dict[str, int] = {}
_owners_lock = threading.RLock()

# 프로세스 단위 부트스트랩 게이트.
# api_server 는 진입 경로에 따라 ``api.api_server`` / ``src.api.api_server``
# 두 모듈 객체로 중복 로드될 수 있다. auth_manager 는 본 모듈 단일 인스턴스를
# 공유하므로, 두 번째 로드의 부트스트랩이 admin 크리덴셜을 덮어쓰지 않도록
# 첫 부트스트랩 결과를 캐시한다. (테스트가 직접 _bootstrap_credentials 를
# 호출하는 경로에는 영향을 주지 않는다.)
_bootstrap_result: tuple[str, str] | None = None


def run_bootstrap_once(_factory: Any) -> tuple[str, str]:
    """모듈 레벨 자격증명 부트스트랩을 프로세스당 1회만 수행합니다."""
    global _bootstrap_result
    if _bootstrap_result is None:
        _bootstrap_result = _factory()
    assert _bootstrap_result is not None
    return _bootstrap_result


def _app_server_module() -> Any:
    """실행 중인 ``api.api_server`` 모듈 객체를 반환합니다.

    진입 경로에 따라 api_server 는 ``api.api_server``(PYTHONPATH=src 실행) 또는
    ``src.api.api_server``(pytest 루트 실행) 로 로드됩니다. sys.modules 에서
    이미 로드된 단일 인스턴스를 찾아 반환하므로 모듈 복제(전역 상태 이중화)를
    막고, 테스트가 ``src.api.api_server.<이름>`` 을 패치한 경우에도 라우트의
    호출 시점 조회가 동일 객체를 보게 되어 패치가 적용됩니다.
    """
    for _name in ("src.api.api_server", "api.api_server"):
        _mod = sys.modules.get(_name)
        if _mod is not None:
            return _mod
    # (방어적 폴백 — 라우트 호출 시점에는 항상 로드 완료 상태)
    import api.api_server

    return api.api_server


async def verify_token(
    credentials: HTTPAuthorizationCredentials = Depends(auth_scheme),
):
    """토큰 유효성을 검증하는 공통 의존성"""
    token = credentials.credentials
    # API Key 또는 JWT 토큰 모두 지원
    user_id = auth_manager.verify_api_key(token) or auth_manager.verify_token(token)

    if not user_id:
        raise HTTPException(
            status_code=401,
            detail="유효하지 않거나 만료된 인증 토큰입니다.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user_id


# --- 세션 격리 의존성 ---
async def get_session_context(x_session_id: str | None = Header(None)) -> str:
    """헤더에서 세션 ID를 추출하고 컨텍스트를 고정합니다.

    ContextVar 주입만 수행하고 세션 객체는 생성하지 않습니다. 임의 헤더 값마다
    세션을 생성하면 인증 사용자가 세션 상한(64)을 채워 타인 세션을 퇴출시키는
    churn이 가능하므로, 세션 생성은 본문 sid 기준 핸들러의 init_session이
    전담합니다.
    """
    sid = x_session_id or "default"
    # [핵심] API 요청 스레드의 컨텍스트 변수에 세션 ID 주입
    from core.session import SessionManager

    SessionManager.set_session_id(sid)
    return sid


def _current_session_generation(session_id: str) -> int:
    """Session lifecycle generation now (0 when the session never existed).

    Direct call on the real surface: an AttributeError fallback here would
    be a capability probe (tests must complete their SessionManager doubles;
    gate: tests/unit/test_session_manager_surface_gate.py).
    """
    from core.session import SessionManager

    return SessionManager.get_session_generation(session_id)


def _owner_entry_is_stale(session_id: str, entry: tuple[Any, ...]) -> bool:
    """True when the reservation's session generation has moved on.

    Eviction/deletion bumps the SessionManager generation; a reservation
    stamped with an older generation (and no live session) no longer
    guards anything and must not block a fresh claim forever
    (round-2 interrogate pin). A just-bound entry whose session init is
    still pending carries the *current* generation, so concurrent claims
    keep losing there.
    """
    if len(entry) <= 2:
        return False
    stored_generation = entry[2]
    if not isinstance(stored_generation, int):
        return False
    if stored_generation == _current_session_generation(session_id):
        return False
    from core.session import SessionManager

    return not SessionManager.session_exists(session_id)


def _bind_session_owner(session_id: str, user_id: str) -> tuple[str, float, int]:
    """Claim an unbound session for ``user_id`` (the only claim site).

    Returns the exact reservation installed by this call so a later cleanup
    can release that reservation without touching a concurrent same-user
    rebind. A concurrent claim by another user that lands between this
    handler's ``_authorize_session`` and this bind must lose here (round-1
    interrogate pin): silently keeping the first owner let the loser build
    into the winner's session. Same-user re-bind refreshes the TTL. A foreign
    reservation whose session generation has moved on (evicted/deleted)
    is reclaimable instead of blocking the id indefinitely.
    """
    with _owners_lock:
        entry = _session_owners.get(session_id)
        if entry is not None and entry[0] != user_id:
            if not _owner_entry_is_stale(session_id, entry):
                raise HTTPException(
                    status_code=403, detail="다른 사용자의 세션에 접근할 수 없습니다."
                )
            entry = None
        # Same-user re-bind refreshes the TTL (round-11 pin): without
        # it a live, active session's owner was swept after 7 days and
        # then locked out of their own session with 403.
        new_entry = (
            user_id,
            time.time(),
            _current_session_generation(session_id),
        )
        _session_owners[session_id] = new_entry
        return new_entry


def _reject_foreign_session_owner(session_id: str, user_id: str) -> None:
    """Deny a session bound to someone else without claiming or resolving it.

    Existence checks that return 404 before this guard turn the status code
    into an existence oracle. This variant is deliberately read-only: an
    unbound id stays unbound so a missing session cannot be reserved here.
    """
    with _owners_lock:
        entry = _session_owners.get(session_id)
        if (
            entry is not None
            and entry[0] != user_id
            and _owner_entry_is_stale(session_id, entry)
        ):
            # Stale reservation for a dead session: dropping it here keeps
            # a deleted id indistinguishable from a never-bound one
            # (round-13 pin — no 403/404 existence oracle).
            del _session_owners[session_id]
            entry = None
    if entry is not None and entry[0] != user_id:
        raise HTTPException(
            status_code=403, detail="다른 사용자의 세션에 접근할 수 없습니다."
        )


def _authorize_session(session_id: str, user_id: str) -> None:
    """Reject access to a foreign or orphaned session without claiming it.

    This function never mutates ``_session_owners``. Claiming is the separate
    ``_bind_session_owner`` call, so a handler that validates a request late
    cannot reserve the id just by running the authorization guard first. The
    check-and-claim version (removed) made every endpoint that forgot the
    validation order leak a session reservation (``e2ce863``, ``4d10aa2``,
    ``012f644`` class).
    """
    from core.session import SessionManager

    with _owners_lock:
        entry = _session_owners.get(session_id)
        if entry is not None:
            if entry[0] != user_id and _owner_entry_is_stale(session_id, entry):
                # Reservation outlived its session (evicted/deleted): the
                # id is claimable again at _bind_session_owner.
                return
            owner = entry[0]
        else:
            # 살아 있는 세션의 소유권이 TTL 스윕으로 사라진 경우, 최초 사용자로
            # 위장한 타인이 삭제/질의할 수 없다. 아직 없는 세션은 업로드 등에서
            # 최초 인증 사용자가 점유할 수 있다.
            if SessionManager.session_exists(session_id):
                raise HTTPException(
                    status_code=403, detail="다른 사용자의 세션에 접근할 수 없습니다."
                )
            return
    if owner != user_id:
        raise HTTPException(
            status_code=403, detail="다른 사용자의 세션에 접근할 수 없습니다."
        )


def _authorize_read(session_id: str, user_id: str, srv: Any) -> None:
    """Read-only session authorization preamble — the single supported path.

    validate → reject-foreign-owner → 404-when-missing → authorize, in that
    order, and never claims: a read does not reserve a session id. The
    sequence used to be copy-pasted per read endpoint (``delete_session``
    inline plus a ``routes_session._authorize_read`` copy whose docstring
    said it followed delete_session), so every ordering fix — the
    403-before-404 existence-oracle rule and the no-claim rule — had to land
    twice and could drift (session-authorization class: ``e2ce863``,
    ``b538621``, ``3bbe9f0``/``4d10aa2``, ``012f644``).

    ``srv`` is the caller's ``_app_server_module()`` result so each route
    module keeps patching the server namespace in its own tests.
    """
    _validate_session_id(session_id)
    # Ownership is a boundary guard: reject a foreign binding before any
    # existence lookup, otherwise 403 vs 404 reveals whether an id exists.
    # This check does not claim the id, so a missing session stays unclaimed.
    _reject_foreign_session_owner(session_id, user_id)
    # Resolve the session before claiming it. A read of a missing id must
    # return 404 without reserving that id for the caller.
    if not srv.SessionManager.session_exists(session_id):
        raise HTTPException(status_code=404, detail="세션을 찾을 수 없습니다.")
    # Authorize without claiming; the session already exists, so an unbound
    # live session stays denied and a missing id was rejected above.
    _authorize_session(session_id, user_id)


def _validate_session_id(session_id: str) -> None:
    """세션 ID 입력 경계 검증 (빈 값·과도한 길이 거부).

    Empty ids fall through SessionManager's falsy-sid handling to the
    "default" session while the owner registry tracks "" — a phantom
    reservation decoupled from the session the upload actually writes
    (round-4 interrogate pin).
    """
    if not session_id:
        raise HTTPException(status_code=400, detail="세션 ID가 비어 있습니다.")
    if len(session_id) > MAX_SESSION_ID_LENGTH:
        raise HTTPException(
            status_code=400,
            detail=f"세션 ID는 {MAX_SESSION_ID_LENGTH}자 이하여야 합니다.",
        )


def _reject_session_mismatch(header_sid: str, body_sid: str) -> None:
    """헤더 세션(X-Session-ID)과 본문 세션(request.session_id) 불일치를 거부합니다.

    ``get_session_context``는 헤더 sid를 ContextVar에 주입하고, 핸들러는
    본문 sid로 RAG를 수행하므로 둘이 다르면 상태 로그·RAG가 서로 다른
    세션에 기록되는 혼선이 발생합니다. 헤더가 명시된 경우(``default``가
    아님)에만 본문과 일치를 강제하고, 헤더 미지정(본문 단독 사용)은
    기존 동작대로 허용합니다.
    """
    if header_sid != "default" and header_sid != body_sid:
        raise HTTPException(
            status_code=400,
            detail="헤더 세션 ID와 본문 세션 ID가 일치하지 않습니다.",
        )


def _session_owner_entry(session_id: str) -> tuple[str, float, int] | None:
    """소유권 항목 스냅샷 (없으면 None). 읽기 전용."""
    with _owners_lock:
        return _session_owners.get(session_id)


def _release_session_owner(session_id: str, snapshot: tuple[Any, ...] | None) -> bool:
    """Release exactly the reservation observed in ``snapshot``.

    Logout and delete act outside the lock and can race a same-user rebind
    that refreshed the tuple (round-11..15 pins). An unconditional pop
    removed the newer reservation and locked the owner out of their own
    session, so release only when the registry still holds the snapshot.
    """
    if snapshot is None:
        return False
    with _owners_lock:
        if _session_owners.get(session_id) != snapshot:
            return False
        _session_owners.pop(session_id, None)
        return True


def _file_owner_entry(file_hash: str) -> _FileOwnerEntry | None:
    """파일 소유권 항목 스냅샷 (없으면 None). 읽기 전용."""
    with _owners_lock:
        return _file_owners.get(file_hash)


def _clear_pending_file_bind(file_hash: str) -> None:
    """Drop one in-flight bind marker after the file has persisted."""
    with _owners_lock:
        _drop_pending_file_bind_locked(file_hash)


def _drop_pending_file_bind_locked(file_hash: str) -> None:
    count = _pending_file_binds.get(file_hash, 0)
    if count <= 1:
        _pending_file_binds.pop(file_hash, None)
    else:
        _pending_file_binds[file_hash] = count - 1


def _undo_file_owner_bind(
    file_hash: str, user_id: str, snapshot: _FileOwnerEntry | None
) -> None:
    """Undo exactly one ``_bind_file_owner`` call (failed-upload rollback).

    Pre-existing membership and retention timestamp are restored, not
    destroyed (round-2 interrogate pin): unbinding unconditionally used
    to strip the uploader's own pre-existing share when their re-upload
    failed. Only what this request added is removed.
    """
    with _owners_lock:
        _drop_pending_file_bind_locked(file_hash)
        entry = _file_owners.get(file_hash)
        if entry is None:
            return
        if snapshot is not None and user_id in snapshot[2]:
            _file_owners[file_hash] = (entry[0], snapshot[1], entry[2])
            return
        remaining = entry[2] - {user_id}
        if remaining:
            bound_at = snapshot[1] if snapshot is not None else entry[1]
            _file_owners[file_hash] = (entry[0], bound_at, remaining)
        else:
            del _file_owners[file_hash]


def _bind_file_owner(file_hash: str, user_id: str) -> None:
    with _owners_lock:
        _pending_file_binds[file_hash] = _pending_file_binds.get(file_hash, 0) + 1
        entry = _file_owners.get(file_hash)
        bound_at = time.time()
        if entry is None:
            _file_owners[file_hash] = (user_id, bound_at, frozenset({user_id}))
        else:
            # A re-upload refreshes retention, so refresh ownership too. Every
            # uploader of the same bytes keeps access for the new window.
            _file_owners[file_hash] = (entry[0], bound_at, entry[2] | {user_id})


def _require_file_owner(file_hash: str, user_id: str) -> None:
    with _owners_lock:
        entry = _file_owners.get(file_hash)
    # fail-closed: 미등록(unbound)이거나 업로드하지 않은 사용자는 403.
    if entry is None or user_id not in entry[2]:
        raise HTTPException(status_code=403, detail="문서에 접근할 권한이 없습니다.")


def _sweep_stale_owners() -> None:
    """만료되었거나 디스크에서 삭제된 소유권 항목을 제거합니다.

    - 세션: TTL(_OWNER_TTL_SECONDS)을 초과한 바인딩 제거
    - 파일: PDF 보존 기간(_PDF_RETENTION_DAYS) 초과 또는 스토리지에 파일이 없는 항목 제거
    """
    now = time.time()
    file_ttl = _PDF_RETENTION_DAYS * 24 * 3600
    with _owners_lock:
        for session_id, entry in list(_session_owners.items()):
            if now - entry[1] > _OWNER_TTL_SECONDS or _owner_entry_is_stale(
                session_id, entry
            ):
                del _session_owners[session_id]
        storage = Path(_app_server_module().PDF_STORAGE_DIR)
        for file_hash, file_entry in list(_file_owners.items()):
            stale = now - file_entry[1] > file_ttl
            # Bind->persist window (round-15 pin): upload binds ownership
            # BEFORE persisting the file (TOCTOU order in routes_docs), so
            # an entry with a pending bind is in-flight, not missing-stale
            # — sweeping it locks the uploader out of their own PDF.
            missing_stale = (
                _pending_file_binds.get(file_hash, 0) <= 0
                and not (storage / f"{file_hash}.pdf").exists()
            )
            if stale or missing_stale:
                del _file_owners[file_hash]


def _sweep_expired_library_files() -> None:
    """보존 기간(_PDF_RETENTION_DAYS)을 초과한 PDF 라이브러리 파일과 그 소유권 항목을 제거합니다."""
    storage = Path(_app_server_module().PDF_STORAGE_DIR)
    if not storage.is_dir():
        return
    cutoff = time.time() - _PDF_RETENTION_DAYS * 24 * 3600
    for path in storage.glob("*.pdf"):
        try:
            if path.stat().st_mtime < cutoff:
                path.unlink()
                with _owners_lock:
                    _file_owners.pop(path.stem, None)
        except OSError as exc:
            # No silent swallowing: a stale-file sweep must not hide I/O errors.
            logger.warning("[SWEEP] failed to sweep %s: %s", path, exc)


# --- PDF 서빙 및 참조 좌표 노출 ---
def _resolve_pdf_path(file_hash: str) -> Path | None:
    """스토리지 루트 내에서 file_hash와 일치하는 PDF 경로를 반환합니다.

    경로 주입을 방지하기 위해 file_hash를 파일명 안전 문자열로 정규화하고,
    최종 후보 경로가 항상 스토리지 루트 내부에 위치하는지 검증합니다.
    """
    storage = Path(_app_server_module().PDF_STORAGE_DIR)
    if not storage.is_dir():
        return None

    # 경로 구분자/상대 경로 제거 (path traversal 방지)
    safe_hash = (file_hash or "").replace("/", "").replace("\\", "").replace("..", "")
    if not safe_hash:
        return None

    # 1) 해시 기반 직접 경로 (upload 엔드포인트가 {hash}.pdf 로 저장한 경우)
    candidate = (storage / safe_hash).with_suffix(".pdf")
    try:
        if candidate.is_file() and candidate.resolve().is_relative_to(
            storage.resolve()
        ):
            return candidate
    except OSError:
        logger.debug("Hash-path PDF check failed; scanning storage", exc_info=True)

    # 2) 스캔 폴백: 다른 이름으로 저장된 동일 콘텐츠 파일 검색.
    # 콘텐츠 해시(SHA256 hex 64자)일 때만 전수 스캔하고, 후보마다
    # 스토리지 루트 내부 검증을 거쳐 독스트링 계약을 유지합니다.
    if len(safe_hash) != 64:
        return None
    try:
        storage_resolved = storage.resolve()
    except OSError:
        return None
    try:
        for index, path in enumerate(storage.glob("*.pdf")):
            if index >= _PDF_SCAN_FALLBACK_LIMIT:
                logger.warning(
                    "[PDF] 스캔 폴백 상한 초과, 중단합니다 (hash=%.8s)",
                    safe_hash,
                )
                break
            try:
                if not path.is_file():
                    continue
                if not path.resolve().is_relative_to(storage_resolved):
                    continue
            except OSError as exc:
                logger.debug("Skipping unreadable PDF candidate %s: %s", path, exc)
            try:
                if compute_file_hash(str(path)) == safe_hash:
                    return path
            except OSError as exc:
                logger.debug("Skipping unhashable PDF candidate %s: %s", path, exc)
    except OSError:
        return None
    return None


def _is_source_document(doc: Any) -> bool:
    """True only for Document-shaped values (round-15 pin).

    A scalar/None/empty item in a sources list is not a document and must
    be dropped by callers instead of being fabricated into an empty
    zero-id source by ``_doc_to_source``.
    """
    if isinstance(doc, dict):
        return "page_content" in doc
    return hasattr(doc, "page_content")


def _doc_to_source(doc: Any, max_chars: int = 200, suffix: str = "") -> dict[str, Any]:
    """검색 결과 Document를 API 소스 딕셔너리로 직렬화합니다.

    기존 page/content 필드를 유지하면서 좌표 및 해시 메타데이터를
    존재할 때만 Optional로 노출합니다 (구버전 클라이언트 호환).
    """
    if isinstance(doc, dict):
        raw_meta = doc.get("metadata")
    else:
        raw_meta = getattr(doc, "metadata", None)
    metadata = raw_meta if isinstance(raw_meta, dict) else {}
    raw_content = (
        doc.get("page_content")
        if isinstance(doc, dict)
        else getattr(doc, "page_content", "")
    )
    text = raw_content if isinstance(raw_content, str) else ""
    truncated = len(text) > max_chars
    # Page goes through the shared strict parser (round-12 pin): bools,
    # garbage strings, negatives and huge ints become None; "2"/2.0 -> 2.
    _page = strict_page_int(metadata.get("page"))
    source: dict[str, Any] = {
        "page": _page,
        "content": text[:max_chars] + (suffix if truncated else ""),
        # Stable join key for citations[].doc_id plus the section label, so
        # clients never have to guess a source by page alone.
        "doc_id": doc_stable_id(doc),
    }
    section = metadata.get("section_path") or metadata.get("current_section")
    if isinstance(section, str) and section:
        source["section"] = section
    for key in (
        "pages",
        "page_coords",
        "word_coords",
        "file_hash",
        "coord_cache_error",
    ):
        if metadata.get(key) is not None:
            # Skip unserializable values (round-9 interrogate pin): one
            # corrupt metadata field must not crash the whole SSE stream.
            # The shared wire probe owns the orjson contract.
            if not json_safe_value(metadata[key]):
                logger.debug("소스 메타데이터 키 직렬화 불가로 생략: %s", key)
                continue
            source[key] = metadata[key]
    return source
