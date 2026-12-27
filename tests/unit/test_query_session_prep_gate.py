"""Query/stream session preparation goes through one shared helper.

The sid validation → mismatch rejection → context pinning → length check →
read-only authorize → document check → owner claim → init sequence was
copy-pasted into both ``query_rag`` and ``stream_query_rag`` (the copies
even carried "same as query_rag" comments), so every ordering fix — the
403-before-document oracle rule and the claim-only-after-valid rule — had
to land twice and could drift between the handlers.
``_prepare_query_session`` is now the only path for the query handlers;
this gate fails any direct use of the sequence steps inside
``query_rag``/``stream_query_rag``. (``delete_session`` authorizes through
the shared read-only preamble owned by ``_deps._authorize_read`` — see
``test_readonly_auth_owner_gate.py`` — and is out of scope here.)
"""

from __future__ import annotations

import ast
import pathlib
import textwrap
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi import HTTPException

import api.routes_chat as routes_chat
from api.schemas import QueryRequest

_SOURCE = pathlib.Path(__file__).resolve().parents[2] / "src" / "api" / "routes_chat.py"
_HELPER = "_prepare_query_session"
_SEQUENCE_CALLS = frozenset(
    {
        "_validate_session_id",
        "_reject_session_mismatch",
        "_authorize_session",
        "_bind_session_owner",
    }
)


class _SequenceCallVisitor(ast.NodeVisitor):
    """Collect session-prep calls outside the shared helper."""

    def __init__(self) -> None:
        self._functions: list[str] = []
        self.problems: list[str] = []

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._functions.append(node.name)
        self.generic_visit(node)
        self._functions.pop()

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        name: str | None = None
        if isinstance(func, ast.Name) and func.id in _SEQUENCE_CALLS:
            name = func.id
        elif isinstance(func, ast.Attribute) and func.attr == "init_session":
            name = "init_session"
        if name is not None:
            owner = self._functions[-1] if self._functions else "<module>"
            # Only the query handlers are restricted: delete_session runs a
            # different (read-only authorize, snapshot release) sequence.
            if owner in {"query_rag", "stream_query_rag"}:
                self.problems.append(f"{owner}:{node.lineno} calls {name}")
        self.generic_visit(node)


def _sequence_violations(source: str) -> list[str]:
    visitor = _SequenceCallVisitor()
    visitor.visit(ast.parse(source))
    return visitor.problems


def test_session_prep_steps_live_only_in_the_helper() -> None:
    problems = _sequence_violations(_SOURCE.read_text(encoding="utf-8"))
    assert not problems, (
        "Prepare query sessions via _prepare_query_session(...) instead of "
        f"replaying the authorize/claim sequence in a handler: {problems}"
    )


def _fake_srv(file_name: object = "doc.pdf") -> tuple[SimpleNamespace, list[str]]:
    calls: list[str] = []
    session_manager = SimpleNamespace(
        set_session_id=lambda _sid: calls.append("set_session_id"),
        get=lambda *_a, **_k: file_name,
        init_session=lambda **_k: calls.append("init_session"),
    )
    return SimpleNamespace(SessionManager=session_manager), calls


def test_helper_authorizes_before_claiming_and_initializes() -> None:
    srv, calls = _fake_srv()
    order: list[str] = []
    with (
        patch.object(
            routes_chat, "_authorize_session", lambda sid, uid: order.append("auth")
        ),
        patch.object(
            routes_chat,
            "_bind_session_owner",
            lambda sid, uid: order.append("bind"),
        ),
    ):
        sid, file_name = routes_chat._prepare_query_session(
            srv,
            QueryRequest(query="hello", session_id="sess-1"),
            user_id="user-a",
            session_ctx="sess-1",
        )
    assert (sid, file_name) == ("sess-1", "doc.pdf")
    assert order == ["auth", "bind"]
    assert calls == ["set_session_id", "init_session"]


def test_helper_rejected_document_check_never_claims() -> None:
    srv, _calls = _fake_srv(file_name=None)

    def _bind(_sid: str, _uid: str) -> None:
        raise AssertionError("rejected query claimed the session")

    with (
        patch.object(routes_chat, "_authorize_session", lambda sid, uid: None),
        patch.object(routes_chat, "_bind_session_owner", _bind),
        pytest.raises(HTTPException) as exc_info,
    ):
        routes_chat._prepare_query_session(
            srv,
            QueryRequest(query="hello", session_id="sess-2"),
            user_id="user-a",
            session_ctx="sess-2",
        )
    assert exc_info.value.status_code == 400


def test_gate_rejects_the_pre_fix_implementations() -> None:
    """The copy-pasted handler shape must fail the detector."""
    old_handler = textwrap.dedent(
        """
        async def stream_query_rag(request, user_id, _session_ctx):
            srv = _app_server_module()
            _validate_session_id(request.session_id)
            _reject_session_mismatch(_session_ctx, sid)
            _authorize_session(sid, user_id)
            _bind_session_owner(sid, user_id)
            srv.SessionManager.init_session(session_id=sid)
        """
    )
    problems = _sequence_violations(old_handler)
    assert "_authorize_session" in str(problems)
    assert "_bind_session_owner" in str(problems)
    assert "init_session" in str(problems)
