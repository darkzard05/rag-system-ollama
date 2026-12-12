"""
Task 22-2: Authentication System
인증 및 토큰 관리 시스템
"""

import base64
import copy
import hashlib
import hmac
import json
import logging
import math
import os
import secrets
import time
import uuid
from contextlib import suppress
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from threading import RLock
from typing import Any, TypeGuard

from common.config import is_test_env
from security import crypto_utils

logger = logging.getLogger(__name__)


def _is_finite_number(value: Any, *, strictly_positive: bool = False) -> bool:
    """True only for a finite, non-bool number (optionally > 0).

    Every auth expiry boundary — JWT ``exp``, ``expires_in``, ``Token``,
    persisted state — uses this one check. Inline ``isinstance`` checks
    drifted four times (``a026c35``, ``2eae3d9``, ``4b92bd1``, ``61c2075``):
    a non-finite value compares False against every deadline, so NaN/Infinity
    tokens never expired, and a huge int raised OverflowError inside
    ``math.isfinite``.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        finite = math.isfinite(value)
    except OverflowError:
        return False
    if not finite:
        return False
    return value > 0 if strictly_positive else True


def _is_str(value: Any) -> TypeGuard[str]:
    """True only for ``str`` identifier/credential values.

    Every auth boundary — user ids, passwords, tokens, API keys, session
    ids, persisted-state fields — rejects non-string input through this
    one check. Inline ``isinstance(x, str)`` guards drifted six times
    (``b9bd700``, ``7e51af0``, ``ca52b2e``, ``0ad9078``, ``0d39f3a``,
    ``68aa6c3``): each round guarded the boundary that raised TypeError
    last (unhashable dict keys, ``.encode()`` on passwords) while sibling
    boundaries stayed unguarded.
    """
    return isinstance(value, str)


class TokenType(Enum):
    """토큰 타입"""

    ACCESS = "access"
    REFRESH = "refresh"
    API_KEY = "api_key"
    TEMPORARY = "temporary"


@dataclass
class Token:
    """토큰"""

    token_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    token_type: TokenType = TokenType.ACCESS
    user_id: str = ""
    token_string: str = field(default_factory=lambda: secrets.token_urlsafe(32))
    created_at: float = field(default_factory=time.time)
    expires_at: float | None = None
    last_used: float | None = None
    is_valid: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)

    def is_expired(self) -> bool:
        """만료 여부 (비유한 expires_at는 만료로 취급 — 영구 유효 방지)."""
        if not self.expires_at:
            return False
        if not _is_finite_number(self.expires_at):
            return True
        return time.time() > self.expires_at


@dataclass
class Session:
    """세션"""

    session_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    user_id: str = ""
    token_id: str = ""
    token_string: str = ""
    created_at: float = field(default_factory=time.time)
    last_activity: float = field(default_factory=time.time)
    expires_at: float = field(default_factory=lambda: time.time() + 3600)
    ip_address: str | None = None
    user_agent: str | None = None
    is_active: bool = True

    def is_valid(self) -> bool:
        """유효 여부"""
        return self.is_active and time.time() < self.expires_at


def _token_to_dict(t: Token) -> dict[str, Any]:
    """Token 을 JSON 직렬화 가능한 dict 로 변환합니다."""
    d = t.__dict__.copy()
    d["token_type"] = t.token_type.value
    return d


def _token_from_dict(d: dict[str, Any]) -> Token:
    """직렬화된 dict 로부터 Token 을 복원합니다."""
    d = dict(d)
    d["token_type"] = TokenType(d["token_type"])
    return Token(**d)


def _secure_atomic_write_text(path: Path, text: str) -> None:
    """민감 파일을 0600 권한으로 원자적으로 기록합니다.

    tmp 파일을 ``os.open(..., 0o600)`` 으로 생성해 생성~chmod 사이
    world-readable 윈도우를 제거하고(CWE-377), ``os.replace`` 후 최종
    파일에도 ``0o600`` 을 적용합니다(CWE-732). Windows에서는 mode/chmod가
    제한적이므로 best-effort로 적용합니다.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    fd = os.open(str(tmp_path), flags, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
    except BaseException:
        with suppress(OSError):
            os.close(fd)
        with suppress(OSError):
            os.unlink(str(tmp_path))
        raise
    with suppress(OSError):
        os.chmod(str(tmp_path), 0o600)
    os.replace(str(tmp_path), str(path))
    with suppress(OSError):
        os.chmod(str(path), 0o600)


class PasswordHasher:
    """비밀번호 해싱"""

    HASH_ALGORITHM = "sha256"
    PROD_ITERATIONS = 100000
    TEST_ITERATIONS = 10

    @classmethod
    def get_iterations(cls) -> int:
        """테스트 환경이거나 명시적 고속 플래그가 켜지면 경량 iteration 반환."""
        if is_test_env() or os.getenv("FAST_HASH_FOR_TESTING") == "true":
            return cls.TEST_ITERATIONS
        return cls.PROD_ITERATIONS

    @staticmethod
    def hash_password(password: str, salt: str | None = None) -> tuple[str, str]:
        """비밀번호 해싱"""
        if not _is_str(password):
            raise TypeError("password must be str")
        if not salt:
            salt = secrets.token_hex(32)

        # PBKDF2 시뮬레이션 (실제로는 bcrypt 등 사용)
        hash_obj = hashlib.pbkdf2_hmac(
            PasswordHasher.HASH_ALGORITHM,
            password.encode("utf-8"),
            salt.encode("utf-8"),
            PasswordHasher.get_iterations(),
        )

        password_hash = base64.b64encode(hash_obj).decode("utf-8")

        return password_hash, salt

    @staticmethod
    def verify_password(password: str, stored_hash: str, salt: str) -> bool:
        """비밀번호 검증.

        현재 환경의 iteration 으로 먼저 검증하고, 불일치 시 프로덕션
        iteration 으로 한 번 더 검증한다. 테스트 환경에서 생성된 경량 해시와
        프로덕션에서 생성된 해시(예: 모듈 import 시점 부트스트랩)가 서로
        호환되도록 하기 위함이다.
        """
        if not _is_str(password) or not _is_str(stored_hash) or not _is_str(salt):
            return False
        computed_hash, _ = PasswordHasher.hash_password(password, salt)

        # 시간 공격 방지 (constant-time comparison)
        if hmac.compare_digest(computed_hash, stored_hash):
            return True

        if PasswordHasher.get_iterations() == PasswordHasher.PROD_ITERATIONS:
            return False

        prod_hash = hashlib.pbkdf2_hmac(
            PasswordHasher.HASH_ALGORITHM,
            password.encode("utf-8"),
            salt.encode("utf-8"),
            PasswordHasher.PROD_ITERATIONS,
        )
        prod_hash_b64 = base64.b64encode(prod_hash).decode("utf-8")
        return hmac.compare_digest(prod_hash_b64, stored_hash)


_DUMMY_HASH_SALT: tuple[str, str] | None = None


def _dummy_password_verify(password: str) -> None:
    """Run one real password verification against a dummy credential.

    Unknown or inactive users must cost the same PBKDF2 work as a known
    user with a wrong password, or response timing enumerates accounts.
    """
    global _DUMMY_HASH_SALT
    if _DUMMY_HASH_SALT is None:
        _DUMMY_HASH_SALT = PasswordHasher.hash_password("timing-equalization-dummy")
    dummy_hash, dummy_salt = _DUMMY_HASH_SALT
    PasswordHasher.verify_password(password, dummy_hash, dummy_salt)


def _add_b64_padding(data: str) -> str:
    """Base64 인코딩된 문자열에 누락된 패딩('=')을 추가합니다."""
    missing = len(data) % 4
    if missing:
        data += "=" * (4 - missing)
    return data


class SimpleJWT:
    """간단한 JWT 토큰 생성/검증"""

    def __init__(self, secret_key: str | None = None, secret_file: str | None = None):
        self.secret_key = (
            secret_key
            or os.getenv("JWT_SECRET_KEY")
            or self._load_or_create_secret(secret_file)
        )

    @staticmethod
    def _load_or_create_secret(secret_file: str | None) -> str:
        """시크릿 파일을 로드하거나 생성합니다 (없으면 무작위 키 반환)."""
        if not secret_file:
            return secrets.token_urlsafe(32)
        path = Path(secret_file)
        try:
            if path.exists() and path.stat().st_size > 0:
                content = path.read_text(encoding="utf-8").strip()
                if content:
                    return content

            secret = secrets.token_urlsafe(32)
            _secure_atomic_write_text(path, secret)
            return secret
        except OSError as e:
            logger.error(
                "JWT 시크릿 파일을 읽거나 쓸 수 없어 임시 키를 사용합니다 (%s): %s. "
                "재시작 시 기존 토큰이 무효화되므로 JWT_SECRET_KEY 환경 변수를 설정하세요.",
                path,
                e,
            )
            return secrets.token_urlsafe(32)

    def create_token(
        self, user_id: str, expires_in: int = 3600, token_id: str | None = None
    ) -> str:
        """토큰 생성 (token_id를 주면 jti로 묶어 세션 단위 철회를 가능하게 한다)."""
        header = {"alg": "HS256", "typ": "JWT"}

        payload = {
            "user_id": user_id,
            "iat": int(time.time()),
            "exp": int(time.time()) + expires_in,
            "jti": token_id or str(uuid.uuid4()),
        }

        # 헤더와 페이로드 인코딩
        header_encoded = (
            base64.urlsafe_b64encode(json.dumps(header).encode()).decode().rstrip("=")
        )

        payload_encoded = (
            base64.urlsafe_b64encode(json.dumps(payload).encode()).decode().rstrip("=")
        )

        # 서명 생성
        message = f"{header_encoded}.{payload_encoded}"
        signature = bytes.fromhex(
            crypto_utils.hmac_sign(self.secret_key, message, "sha256")
        )

        signature_encoded = base64.urlsafe_b64encode(signature).decode().rstrip("=")

        return f"{message}.{signature_encoded}"

    def verify_token(self, token: str) -> dict[str, Any] | None:
        """토큰 검증"""
        try:
            parts = token.split(".")
            if len(parts) != 3:
                return None

            header_encoded, payload_encoded, signature_encoded = parts
            # 발급된 토큰은 패딩을 제거한 정규형이다. '='를 임의로 덧붙인
            # 문자열도 같은 바이트로 디코딩되지만 deny-list는 문자열을
            # 조회하므로 철회를 우회할 수 있다.
            if any("=" in part for part in parts):
                return None

            # 서명 검증
            message = f"{header_encoded}.{payload_encoded}"
            expected_signature = bytes.fromhex(
                crypto_utils.hmac_sign(self.secret_key, message, "sha256")
            )

            # 엄격 디코딩: urlsafe_b64decode는 base64 알파벳 밖 문자를 버려
            # 서명 뒤에 '!'를 붙여도 원래 서명이 복원된다. 철회된 토큰이
            # deny-list 조회를 피해 통과하지 않도록 비알파벳 문자를 거부한다.
            signature = base64.b64decode(
                _add_b64_padding(signature_encoded), altchars=b"-_", validate=True
            )

            # b64decode accepts both alphabets and ignores unused trailing bits,
            # so multiple strings carry the same signature bytes. The deny-list
            # stores the exact issued string; require its canonical encoding so
            # a revoked token cannot be revived by rewriting its signature.
            canonical_signature = (
                base64.urlsafe_b64encode(signature).decode().rstrip("=")
            )
            if not hmac.compare_digest(canonical_signature, signature_encoded):
                return None

            if not hmac.compare_digest(signature, expected_signature):
                return None

            # 페이로드 디코딩
            payload_json = base64.b64decode(
                _add_b64_padding(payload_encoded), altchars=b"-_", validate=True
            ).decode("utf-8")

            payload = json.loads(payload_json)

            # 만료 확인 — 비유한 exp는 거부한다 (round-13 pin): NaN/Infinity
            # 와의 비교는 항상 False라 영원히 유효한 토큰이 된다.
            exp = payload.get("exp")
            if not _is_finite_number(exp):
                return None
            if exp < time.time():
                return None

            return payload

        except Exception:
            return None


def _valid_expires_in(expires_in: Any) -> bool:
    """expires_in must be None or a finite positive number (round-10 pin)."""
    return expires_in is None or _is_finite_number(expires_in, strictly_positive=True)


class AuthenticationManager:
    """인증 관리자"""

    def __init__(self, state_file: str | None = None, secret_file: str | None = None):
        self._state_file = (
            state_file
            or os.getenv("AUTH_STATE_FILE")
            or str(Path(".model_cache") / "auth_state.json")
        )
        self._secret_file = (
            secret_file
            or os.getenv("AUTH_SECRET_FILE")
            or str(Path(".model_cache") / ".jwt_secret")
        )
        self._users: dict[
            str, dict[str, Any]
        ] = {}  # user_id -> {password_hash, salt, ...}
        self._tokens: dict[str, Token] = {}
        self._tokens_by_string: dict[str, Token] = {}  # token_string -> Token
        self._sessions: dict[str, Session] = {}
        self._api_keys: dict[str, Token] = {}  # api_key_string -> Token object
        self._failed_logins: dict[str, list[float]] = {}  # user_id -> [timestamps]
        self._failed_logins_by_ip: dict[str, list[float]] = {}  # ip -> [timestamps]
        self._deny_list: set[str] = set()
        self._revoked_token_ids: set[str] = set()
        self._lock = RLock()
        self._max_failed_attempts = 5
        self._max_failed_attempts_per_ip = 30  # 전역 IP 브루트포스 차단 임계값
        self._lockout_duration = 900  # 15분
        self._load_state()
        self._jwt = SimpleJWT(secret_file=self._secret_file)

    def _load_state(self) -> None:
        """디스크에서 인증 상태를 복원합니다.

        파일 없음은 정상적인 최초 실행으로 빈 상태에서 시작하지만,
        손상된 파일은 fail-closed로 기동을 중단한다. 무음으로 빈
        상태로 시작하면 deny-list가 소실되어 철회된 JWT가 부트스트랩
        후 다시 유효해진다.
        """
        path = Path(self._state_file)
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except FileNotFoundError:
            return
        except (OSError, json.JSONDecodeError) as e:
            logger.error(
                "auth state 로드 실패 (%s): %s — 손상된 상태로 기동하지 않습니다",
                self._state_file,
                e,
            )
            raise RuntimeError(
                f"auth state file is corrupt or unreadable: {self._state_file}"
            ) from e

        def corrupt(reason: str) -> RuntimeError:
            logger.error(
                "auth state 구조 오류 (%s): %s — 손상된 상태로 기동하지 않습니다",
                self._state_file,
                reason,
            )
            return RuntimeError(
                f"auth state file is corrupt or unreadable: {self._state_file} ({reason})"
            )

        def is_number(value: Any) -> bool:
            return _is_finite_number(value)

        if not isinstance(data, dict):
            raise corrupt("top level is not an object")
        for required in ("users", "sessions", "api_keys", "deny_list"):
            if required not in data:
                raise corrupt(f"missing {required}")

        users = data["users"]
        if not isinstance(users, dict):
            raise corrupt("users is not an object")
        for user_id, entry in users.items():
            if not isinstance(entry, dict):
                raise corrupt(f"user {user_id!r} entry is not an object")
            if not _is_str(entry.get("password_hash")) or not _is_str(
                entry.get("salt")
            ):
                raise corrupt(f"user {user_id!r} entry is malformed")
            if "is_active" in entry and not isinstance(entry["is_active"], bool):
                raise corrupt(f"user {user_id!r} is_active is not a boolean")
        self._users = users

        sessions = data["sessions"]
        if not isinstance(sessions, dict):
            raise corrupt("sessions is not an object")
        restored_sessions: dict[str, Session] = {}
        for sid, s in sessions.items():
            # Missing expires_at must fail closed (round-11 pin): the
            # dataclass default would resurrect a partial/corrupt record
            # as a freshly-valid session.
            if not isinstance(s, dict) or not is_number(s.get("expires_at")):
                raise corrupt(f"session {sid!r} expires_at missing or not a number")
            session: Session | None = None
            with suppress(TypeError):
                session = Session(**s)
            if session is not None and not _is_str(session.token_string):
                session.token_string = ""
            if session is not None and session.is_valid():
                restored_sessions[sid] = session
        self._sessions = restored_sessions

        api_keys = data["api_keys"]
        if not isinstance(api_keys, dict):
            raise corrupt("api_keys is not an object")
        restored_keys: dict[str, Token] = {}
        for key, t in api_keys.items():
            if not isinstance(t, dict):
                raise corrupt("api_keys entry is not an object")
            if t.get("expires_at") is not None and not is_number(t.get("expires_at")):
                raise corrupt("api_keys entry expires_at is not a number")
            try:
                restored_keys[key] = _token_from_dict(t)
            except (KeyError, TypeError, ValueError) as e:
                raise corrupt(f"api_keys entry malformed: {e}") from e
        self._api_keys = restored_keys

        deny_list = data["deny_list"]
        if not isinstance(deny_list, list) or not all(
            _is_str(item) for item in deny_list
        ):
            raise corrupt("deny_list is not a list of strings")
        self._deny_list = set(deny_list)

        revoked_ids = data.get("revoked_token_ids", [])
        if not isinstance(revoked_ids, list) or not all(
            _is_str(item) for item in revoked_ids
        ):
            raise corrupt("revoked_token_ids is not a list of strings")
        self._revoked_token_ids = set(revoked_ids)

    def _save_state(self) -> bool:
        """인증 상태를 디스크에 원자적으로 저장합니다. 성공 여부를 반환한다."""
        try:
            payload = {
                "users": self._users,
                "sessions": {sid: s.__dict__ for sid, s in self._sessions.items()},
                "api_keys": {
                    key: _token_to_dict(t) for key, t in self._api_keys.items()
                },
                "deny_list": sorted(self._deny_list),
                "revoked_token_ids": sorted(self._revoked_token_ids),
            }
            path = Path(self._state_file)
            _secure_atomic_write_text(path, json.dumps(payload, ensure_ascii=False))
            return True
        except OSError as e:
            logger.warning("auth state 저장 실패 (%s): %s", self._state_file, e)
            return False

    def register_user(
        self,
        user_id: str,
        username: str,
        password: str,
        role: str = "user",
    ) -> bool:
        """사용자 등록"""
        if not _is_str(password) or not _is_str(user_id):
            return False
        with self._lock:
            if user_id in self._users:
                return False

            password_hash, salt = PasswordHasher.hash_password(password)

            self._users[user_id] = {
                "username": username,
                "password_hash": password_hash,
                "salt": salt,
                "role": role,
                "created_at": time.time(),
                "last_login": None,
                "is_active": True,
            }

            if not self._save_state():
                del self._users[user_id]
                return False
            return True

    def authenticate(
        self,
        user_id: str,
        password: str,
        ip_address: str | None = None,
        user_agent: str | None = None,
    ) -> tuple[str, str] | None:  # (access_token, session_id)
        """사용자 인증"""
        if not _is_str(user_id) or (ip_address is not None and not _is_str(ip_address)):
            return None
        with self._lock:
            user_data = self._users.get(user_id)
            if not isinstance(user_data, dict):
                # Record the failure too (round-5 interrogate pin):
                # unknown-user spraying otherwise never accumulates on the
                # per-IP counter, bypassing the IP lockout entirely.
                self._record_failed_login(user_id, ip_address)
                _dummy_password_verify(password)
                return None

            # 활성 여부 확인
            if not user_data.get("is_active"):
                self._record_failed_login(user_id, ip_address)
                _dummy_password_verify(password)
                return None

            # 잠금 확인
            if self._is_user_locked(user_id, ip_address):
                _dummy_password_verify(password)
                return None

            # 비밀번호 검증
            stored_hash = user_data.get("password_hash")
            stored_salt = user_data.get("salt")
            if not _is_str(stored_hash) or not _is_str(stored_salt):
                _dummy_password_verify(password)
                return None
            if not PasswordHasher.verify_password(password, stored_hash, stored_salt):
                self._record_failed_login(user_id, ip_address)
                return None

            # 성공
            self._clear_failed_logins(user_id)
            user_data["last_login"] = time.time()

            # 토큰 생성 — JWT jti를 Token 식별자에 묶어 세션 단위 철회가
            # 토큰 문자열 유실(재시작) 시에도 성립하게 한다.
            access_token = Token(
                token_type=TokenType.ACCESS,
                user_id=user_id,
                expires_at=time.time() + 3600,
            )
            access_token_str = self._jwt.create_token(
                user_id, expires_in=3600, token_id=access_token.token_id
            )
            access_token.token_string = access_token_str
            self._tokens[access_token.token_id] = access_token
            self._tokens_by_string[access_token_str] = access_token

            # 세션 생성
            session = Session(
                user_id=user_id,
                token_id=access_token.token_id,
                token_string=access_token_str,
                ip_address=ip_address,
                user_agent=user_agent,
            )
            self._sessions[session.session_id] = session

            if not self._save_state():
                self._tokens.pop(access_token.token_id, None)
                self._tokens_by_string.pop(access_token_str, None)
                self._sessions.pop(session.session_id, None)
                return None
            return access_token_str, session.session_id

    def is_admin(self, user_id: str) -> bool:
        """관리자 역할 여부"""
        with self._lock:
            user_data = self._users.get(user_id)
            return bool(
                isinstance(user_data, dict) and user_data.get("role") == "admin"
            )

    def authenticate_by_username(
        self,
        username: str,
        password: str,
        ip_address: str | None = None,
        user_agent: str | None = None,
    ) -> tuple[str, str] | None:
        """사용자 이름 기반 인증 (로그인 엔드포인트용)"""
        with self._lock:
            user_id = next(
                (
                    uid
                    for uid, u in self._users.items()
                    if isinstance(u, dict) and u.get("username") == username
                ),
                None,
            )
        if user_id is None:
            _dummy_password_verify(password)
            return None
        return self.authenticate(user_id, password, ip_address, user_agent)

    def _is_user_locked(self, user_id: str, ip_address: str | None = None) -> bool:
        """사용자 또는 IP 기준 잠금 여부 (크로스 사용자 브루트포스 방지)."""
        if user_id in self._failed_logins:
            recent = [
                ts
                for ts in self._failed_logins[user_id]
                if time.time() - ts < self._lockout_duration
            ]
            if len(recent) >= self._max_failed_attempts:
                return True
        if ip_address and ip_address in self._failed_logins_by_ip:
            recent_ip = [
                ts
                for ts in self._failed_logins_by_ip[ip_address]
                if time.time() - ts < self._lockout_duration
            ]
            if len(recent_ip) >= self._max_failed_attempts_per_ip:
                return True
        return False

    def _record_failed_login(self, user_id: str, ip_address: str | None = None) -> None:
        """실패한 로그인을 사용자 및 IP 모두에 기록한다."""
        self._failed_logins.setdefault(user_id, []).append(time.time())
        if ip_address:
            self._failed_logins_by_ip.setdefault(ip_address, []).append(time.time())

    def _clear_failed_logins(self, user_id: str):
        """실패한 로그인 기록 초기화"""
        if user_id in self._failed_logins:
            del self._failed_logins[user_id]

    def _user_is_active(self, user_id: str) -> bool:
        """사용자가 존재하고 비활성화되지 않았는가 (자격증명 검증 공용)."""
        if not _is_str(user_id):
            return False
        entry = self._users.get(user_id)
        return isinstance(entry, dict) and bool(entry.get("is_active"))

    def verify_token(self, token_string: str) -> str | None:  # user_id
        """토큰 검증 (지속된 deny-list 를 무효화의 근거로 사용)"""
        if not _is_str(token_string):
            return None
        with self._lock:
            if token_string in self._deny_list:
                return None

            payload = self._jwt.verify_token(token_string)

            if not payload:
                return None

            if payload.get("jti") in self._revoked_token_ids:
                return None

            user_id = payload.get("user_id")

            if not user_id or not self._user_is_active(user_id):
                return None

            return user_id

    def revoke_token(self, token_string: str) -> bool:
        """JWT 접근 토큰 또는 API 키를 명시적으로 무효화합니다.

        Returns False when the revocation could not be persisted: the
        in-memory deny still applies in this process, but reporting
        success would resurrect the token on restart.
        """
        if not _is_str(token_string):
            return False
        with self._lock:
            if token_string in self._deny_list:
                return self._save_state()
            if self._jwt.verify_token(token_string) is not None:
                self._deny_list.add(token_string)
                return self._save_state()
            return self.revoke_api_key(token_string)

    def create_api_key(self, user_id: str, expires_in: int | None = None) -> str:
        """API 키 생성"""
        if not _is_str(user_id):
            return ""
        if not _valid_expires_in(expires_in):
            return ""
        with self._lock:
            if user_id not in self._users:
                return ""

            api_key_str = f"sk_{secrets.token_urlsafe(32)}"
            expires_at = (time.time() + expires_in) if expires_in else None

            api_key_token = Token(
                token_type=TokenType.API_KEY,
                user_id=user_id,
                token_string=api_key_str,
                expires_at=expires_at,
            )
            self._api_keys[api_key_str] = api_key_token

            if not self._save_state():
                del self._api_keys[api_key_str]
                return ""
            return api_key_str

    def register_fixed_api_key(
        self, user_id: str, api_key_str: str, expires_in: int | None = None
    ) -> bool:
        """[보안] 고정된 API 키 등록 (CI/Test 용)"""
        if not _is_str(user_id) or not _is_str(api_key_str) or not api_key_str:
            return False
        if not _valid_expires_in(expires_in):
            return False
        with self._lock:
            if user_id not in self._users:
                return False

            expires_at = (time.time() + expires_in) if expires_in else None
            api_key_token = Token(
                token_type=TokenType.API_KEY,
                user_id=user_id,
                token_string=api_key_str,
                expires_at=expires_at,
            )
            self._api_keys[api_key_str] = api_key_token
            if not self._save_state():
                del self._api_keys[api_key_str]
                return False
            return True

    def verify_api_key(self, api_key: str) -> str | None:  # user_id
        """API 키 검증 (만료 확인 포함)"""
        if not _is_str(api_key):
            return None
        with self._lock:
            token_obj = self._api_keys.get(api_key)
            if not token_obj:
                return None

            if token_obj.is_expired() or not token_obj.is_valid:
                # 만료되거나 무효화된 키 자동 삭제
                del self._api_keys[api_key]
                return None

            if not self._user_is_active(token_obj.user_id):
                return None

            token_obj.last_used = time.time()
            return token_obj.user_id

    def revoke_api_key(self, api_key: str) -> bool:
        """API 키 취소 (영속화 실패 시 False)"""
        if not _is_str(api_key):
            return False
        with self._lock:
            if api_key in self._api_keys:
                del self._api_keys[api_key]
                return self._save_state()
            return False

    def get_session(self, session_id: str) -> Session | None:
        """세션 조회 — 복사본 반환 (round-3 interrogate pin).

        Live 객체를 그대로 돌려주면 호출자가 보유 참조를 변이해 로그아웃된
        세션까지 되살릴 수 있다. Session 필드는 전부 스칼라라 얕은 복사로
        소유권 경계가 끊긴다.
        """
        if not _is_str(session_id):
            return None
        with self._lock:
            session = self._sessions.get(session_id)
            return copy.copy(session) if session is not None else None

    def logout(self, session_id: str) -> bool:
        """로그아웃 (세션 비활성화 + 연결된 접근 토큰 무효화)"""
        if not _is_str(session_id):
            return False
        with self._lock:
            session = self._sessions.get(session_id)
            if not session:
                return False

            session.is_active = False

            # Revoke by token id too (round-6 interrogate pin): after a
            # restart the in-memory token map is empty and a persisted
            # session may lack token_string — the id (bound into the JWT
            # jti at issuance) still identifies the token to deny.
            if session.token_id:
                self._revoked_token_ids.add(session.token_id)

            linked = self._tokens.get(session.token_id)
            if linked is not None:
                linked.is_valid = False
            # The in-memory token map is empty after a restart, so the session
            # must carry its token string for logout to revoke it.
            token_string = (
                linked.token_string if linked is not None else ""
            ) or session.token_string
            # Only real strings may enter the persisted deny-list
            # (round-12 pin): a malformed persisted token_string (e.g. an
            # int) would poison the file and fail the next startup load.
            if _is_str(token_string) and token_string:
                self._deny_list.add(token_string)

            return self._save_state()

    def upsert_admin_credentials(
        self, user_id: str, username: str, password: str
    ) -> bool:
        """관리자 계정 생성/비밀번호 갱신 (부트스트랩 전용, 멱등)."""
        if not _is_str(user_id) or not _is_str(password):
            return False
        with self._lock:
            previous = self._users.get(user_id)
            password_hash, salt = PasswordHasher.hash_password(password)
            self._users[user_id] = {
                "username": username,
                "password_hash": password_hash,
                "salt": salt,
                "role": "admin",
                "created_at": time.time(),
                "last_login": None,
                "is_active": True,
            }
            if not self._save_state():
                if previous is None:
                    del self._users[user_id]
                else:
                    self._users[user_id] = previous
                return False
            return True

    def get_statistics(self) -> dict[str, Any]:
        """통계"""
        with self._lock:
            active_sessions = sum(1 for s in self._sessions.values() if s.is_valid())

            return {
                "total_users": len(self._users),
                "total_tokens": len(self._tokens),
                "active_sessions": active_sessions,
                "total_sessions": len(self._sessions),
                "api_keys": len(self._api_keys),
                "locked_users": sum(
                    1 for uid in self._failed_logins if self._is_user_locked(uid)
                ),
                "locked_ips": sum(
                    1
                    for ip in self._failed_logins_by_ip
                    if self._is_user_locked("", ip)
                ),
            }
