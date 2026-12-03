"""Pin the split between authorizing a session and claiming its ownership.

Four fixes had to correct handlers that claimed a session before validating the
request (``3bbe9f0``/``4d10aa2`` upload, ``e2ce863`` query, ``b538621`` orphan
claim, ``012f644`` missing-session delete). The old ``_require_session_owner``
combined the check with the claim, so calling it in the wrong order reserved
the id. Authorization is now read-only and claiming is explicit.
"""

from __future__ import annotations

import ast
import pathlib

import pytest
import src.api.api_server as api
from fastapi import HTTPException

from api import _deps as deps
from core.session import SessionManager

_API_ROOT = pathlib.Path(__file__).resolve().parents[2] / "src" / "api"
_CLAIM_OWNER = ("_deps.py", "_bind_session_owner")


@pytest.fixture(autouse=True)
def _reset_registry():
    deps._session_owners.clear()
    SessionManager.reset()
    yield
    deps._session_owners.clear()
    SessionManager.reset()


def test_check_and_claim_helper_is_gone() -> None:
    assert not hasattr(deps, "_require_session_owner"), (
        "Reintroducing a combined authorize+claim helper re-opens the "
        "claim-before-validation class; use _authorize_session then "
        "_bind_session_owner at the point where the request is known valid."
    )
    assert not hasattr(api, "_require_session_owner")


def test_authorize_does_not_claim_an_unknown_session() -> None:
    deps._authorize_session("never-created", "user-a")
    assert "never-created" not in deps._session_owners


def test_authorize_rejects_an_orphaned_live_session_without_claiming_it() -> None:
    SessionManager.init_session(session_id="orphan")
    with pytest.raises(HTTPException) as exc_info:
        deps._authorize_session("orphan", "user-a")
    assert exc_info.value.status_code == 403
    assert "orphan" not in deps._session_owners


def test_claim_is_first_wins_and_authorization_is_read_only() -> None:
    deps._authorize_session("fresh", "user-a")
    deps._bind_session_owner("fresh", "user-a")
    deps._authorize_session("fresh", "user-a")
    assert deps._session_owners["fresh"][0] == "user-a"

    with pytest.raises(HTTPException) as exc_info:
        deps._authorize_session("fresh", "user-b")
    assert exc_info.value.status_code == 403
    assert deps._session_owners["fresh"][0] == "user-a"


def _is_ownership_target(node: ast.AST) -> bool:
    if isinstance(node, ast.Name):
        return node.id == "_session_owners"
    return (
        isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Name)
        and node.value.id == "_session_owners"
    )


def _claims_ownership(node: ast.AST) -> bool:
    if isinstance(node, ast.Assign):
        return any(_is_ownership_target(target) for target in node.targets)
    if isinstance(node, (ast.AugAssign, ast.AnnAssign)):
        return _is_ownership_target(node.target)
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "_session_owners"
        and node.func.attr in {"setdefault", "update"}
    )


def _claiming_functions(source: str) -> list[str]:
    tree = ast.parse(source)
    found: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if any(
            _claims_ownership(child) for child in ast.walk(node) if child is not node
        ):
            found.append(node.name)
    return found


def test_only_bind_session_owner_claims_ownership() -> None:
    """A combined authorize+claim helper must fail on its write, not its name."""
    problems: list[str] = []
    for path in _API_ROOT.rglob("*.py"):
        for name in _claiming_functions(path.read_text(encoding="utf-8")):
            if (path.name, name) != _CLAIM_OWNER:
                problems.append(f"{path.name}: {name}")
    assert not problems, (
        "Only _deps._bind_session_owner may claim a session. A guard that "
        "writes the registry re-opens the claim-before-validation class; "
        f"authorization must stay read-only: {problems}"
    )


def test_gate_rejects_the_removed_check_and_claim_helper() -> None:
    old = """\
def _require_session_owner(session_id, user_id):
    with _owners_lock:
        entry = _session_owners.get(session_id)
        if entry is None:
            _session_owners[session_id] = (user_id, time.time())
"""
    assert "_require_session_owner" in _claiming_functions(old)
