"""Reject non-string auth identifiers through one shared check.

Identifier/credential type guards drifted boundary by boundary: tokens and
session ids (``b9bd700``), passwords (``7e51af0``), user ids (``ca52b2e``),
unhashable user/ip inputs (``0ad9078``), fixed API keys (``0d39f3a``), and
persisted deny-list strings (``68aa6c3``) were each fixed at the site that
raised TypeError last, while sibling boundaries (``create_api_key``,
``register_fixed_api_key``, ``upsert_admin_credentials``, ``_user_is_active``
via JWT payloads, ``verify_password`` stored-hash/salt) stayed unguarded
and raised on the same inputs. ``_is_str`` is now the only string check in
the module; this gate fails any inline ``isinstance(x, str)`` outside it
and pins every public boundary against non-string values.
"""

from __future__ import annotations

import ast
import pathlib
import textwrap

import pytest

from security.auth_system import AuthenticationManager, PasswordHasher, _is_str

_SOURCE = (
    pathlib.Path(__file__).resolve().parents[2] / "src" / "security" / "auth_system.py"
)
_HELPER = "_is_str"

# Public/credential boundaries that must reject non-string inputs by
# returning their failure sentinel instead of raising.
_BOUNDARIES = (
    "hash_password",
    "verify_password",
    "register_user",
    "authenticate",
    "verify_token",
    "revoke_token",
    "create_api_key",
    "register_fixed_api_key",
    "verify_api_key",
    "revoke_api_key",
    "get_session",
    "logout",
    "upsert_admin_credentials",
    "_user_is_active",
)

_BAD_VALUES = (None, 123, 1.5, ["x"], {"x": 1}, b"bytes", True, object())


class _StrCallVisitor(ast.NodeVisitor):
    """Collect ``isinstance(x, str)`` calls outside the shared helper."""

    def __init__(self) -> None:
        self._functions: list[str] = []
        self.problems: list[str] = []

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._functions.append(node.name)
        self.generic_visit(node)
        self._functions.pop()

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Call(self, node: ast.Call) -> None:
        if (
            isinstance(node.func, ast.Name)
            and node.func.id == "isinstance"
            and len(node.args) == 2
            and isinstance(node.args[1], ast.Name)
            and node.args[1].id == "str"
        ):
            owner = self._functions[-1] if self._functions else "<module>"
            if owner != _HELPER:
                self.problems.append(
                    f"{owner}:{node.lineno} calls isinstance(..., str)"
                )
        self.generic_visit(node)


def _str_violations(source: str) -> list[str]:
    visitor = _StrCallVisitor()
    visitor.visit(ast.parse(source))
    return visitor.problems


def test_only_the_shared_helper_checks_strings() -> None:
    problems = _str_violations(_SOURCE.read_text(encoding="utf-8"))
    assert not problems, (
        "Validate auth identifiers with _is_str(...) instead of an inline "
        f"isinstance(..., str) check: {problems}"
    )


def test_every_boundary_uses_the_helper() -> None:
    tree = ast.parse(_SOURCE.read_text(encoding="utf-8"))
    guarded: dict[str, bool] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in _BOUNDARIES:
            guarded[node.name] = any(
                isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Name)
                and sub.func.id == _HELPER
                for sub in ast.walk(node)
            )
    missing = [name for name in _BOUNDARIES if not guarded.get(name)]
    assert not missing, f"Boundaries not using _is_str: {missing}"


def test_helper_accepts_only_str() -> None:
    assert _is_str("x") is True
    assert _is_str("") is True
    for value in _BAD_VALUES:
        assert _is_str(value) is False, value


@pytest.fixture
def mgr(tmp_path: pathlib.Path) -> AuthenticationManager:
    manager = AuthenticationManager(
        state_file=str(tmp_path / "auth_state.json"),
        secret_file=str(tmp_path / ".jwt_secret"),
    )
    assert manager.register_user("u1", "alice", "pw12345") is True
    return manager


def test_password_hasher_rejects_non_strings(mgr: AuthenticationManager) -> None:
    for value in _BAD_VALUES:
        with pytest.raises(TypeError):
            PasswordHasher.hash_password(value)  # type: ignore[arg-type]
        assert PasswordHasher.verify_password(value, "hash", "salt") is False  # type: ignore[arg-type]
    # Stored credential fields are server-side state, but a malformed
    # persisted value must fail closed, not raise AttributeError.
    assert PasswordHasher.verify_password("pw12345", 123, "salt") is False  # type: ignore[arg-type]
    assert PasswordHasher.verify_password("pw12345", "hash", ["salt"]) is False  # type: ignore[arg-type]
    assert mgr.authenticate("u1", 123) is None  # type: ignore[arg-type]
    assert mgr.authenticate("ghost", 123) is None  # type: ignore[arg-type]


@pytest.mark.parametrize("value", _BAD_VALUES, ids=repr)
def test_user_id_boundaries_reject_non_strings(
    mgr: AuthenticationManager, value: object
) -> None:
    assert mgr.register_user(value, "bob", "pw12345") is False  # type: ignore[arg-type]
    assert mgr.authenticate(value, "pw12345") is None  # type: ignore[arg-type]
    assert mgr.create_api_key(value) == ""  # type: ignore[arg-type]
    assert mgr.register_fixed_api_key(value, "sk_fixed") is False  # type: ignore[arg-type]
    assert mgr.upsert_admin_credentials(value, "root", "pw12345") is False  # type: ignore[arg-type]
    assert mgr._user_is_active(value) is False  # type: ignore[arg-type]


@pytest.mark.parametrize("value", _BAD_VALUES, ids=repr)
def test_token_and_session_boundaries_reject_non_strings(
    mgr: AuthenticationManager, value: object
) -> None:
    assert mgr.verify_token(value) is None  # type: ignore[arg-type]
    assert mgr.revoke_token(value) is False  # type: ignore[arg-type]
    assert mgr.verify_api_key(value) is None  # type: ignore[arg-type]
    assert mgr.revoke_api_key(value) is False  # type: ignore[arg-type]
    assert mgr.get_session(value) is None  # type: ignore[arg-type]
    assert mgr.logout(value) is False  # type: ignore[arg-type]
    assert mgr.register_fixed_api_key("u1", value) is False  # type: ignore[arg-type]


def test_ip_and_password_boundaries_reject_non_strings(
    mgr: AuthenticationManager,
) -> None:
    assert mgr.authenticate("u1", "pw12345", ip_address=["1.2.3.4"]) is None  # type: ignore[arg-type]
    assert mgr.register_user("u2", "bob", 12345) is False  # type: ignore[arg-type]
    assert mgr.upsert_admin_credentials("admin1", "root", 12345) is False  # type: ignore[arg-type]


def test_gate_rejects_the_pre_fix_implementations() -> None:
    """Both past implementation shapes must fail the detector."""
    old_register = textwrap.dedent(
        """
        def register_user(self, user_id, username, password):
            if not isinstance(password, str):
                return False
            if user_id in self._users:
                return False
        """
    )
    old_verify_key = textwrap.dedent(
        """
        def verify_api_key(self, api_key):
            if not isinstance(api_key, str):
                return None
            token_obj = self._api_keys.get(api_key)
        """
    )
    assert _str_violations(old_register)
    assert _str_violations(old_verify_key)
