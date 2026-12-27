"""The read-only session authorization preamble has one owner.

validate -> reject-foreign-owner -> 404-when-missing -> authorize, never
claiming, was copy-pasted per read endpoint: inline in ``delete_session``
and again as ``routes_session._authorize_read`` (whose docstring said it
followed delete_session), on top of the earlier authorize/claim ordering
fixes (``e2ce863``, ``b538621``, ``3bbe9f0``/``4d10aa2``, ``012f644``) and
the ``_prepare_query_session`` single-sourcing (``5d2cd70``). Every
ordering fix — the 403-before-404 existence-oracle rule and the no-claim
rule — had to land in each copy and could drift.

``_deps._authorize_read`` is now the only path; this gate fails any module
outside ``_deps.py`` that (a) calls ``_reject_foreign_session_owner``
itself or (b) re-derives the exists-404 + ``_authorize_session`` shape.
Proof flags the real second copy (``13154f1:src/api/routes_session.py``)
and the real inline copy (``c8cc36e:src/api/routes_chat.py``).
"""

from __future__ import annotations

import ast
import pathlib
import subprocess
import textwrap
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from api import _deps as deps
from core.session import SessionManager

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_API_ROOT = _ROOT / "src" / "api"
_OWNER_FILE = "_deps.py"
_OWNER = "_authorize_read"
_FOREIGN_REJECT = "_reject_foreign_session_owner"
_AUTHORIZE = "_authorize_session"


def _call_name(func: ast.expr) -> str | None:
    """Bare name or attribute tail of a call target."""
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def _is_http_exception_404(node: ast.Raise) -> bool:
    if not isinstance(node.exc, ast.Call):
        return False
    if _call_name(node.exc.func) != "HTTPException":
        return False
    status = next(
        (kw.value for kw in node.exc.keywords if kw.arg == "status_code"),
        node.exc.args[0] if node.exc.args else None,
    )
    return isinstance(status, ast.Constant) and status.value == 404


def _has_exists_404_gate(node: ast.AST) -> bool:
    """True when an ``if ... session_exists(...): raise HTTPException(404)`` appears."""
    for if_node in ast.walk(node):
        if not isinstance(if_node, ast.If):
            continue
        test = if_node.test
        while isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
            test = test.operand
        probes_exists = any(
            isinstance(child, ast.Call) and _call_name(child.func) == "session_exists"
            for child in ast.walk(test)
        )
        if not probes_exists:
            continue
        raises_404 = any(
            _is_http_exception_404(raise_node)
            for stmt in (*if_node.body, *if_node.orelse)
            for raise_node in ast.walk(stmt)
            if isinstance(raise_node, ast.Raise)
        )
        if raises_404:
            return True
    return False


def _preamble_violations(source: str) -> list[str]:
    """Functions outside the owner that re-derive the read-only preamble."""
    problems: list[str] = []
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        calls_foreign_reject = False
        calls_authorize = False
        for child in ast.walk(node):
            if isinstance(child, ast.Call):
                name = _call_name(child.func)
                if name == _FOREIGN_REJECT:
                    calls_foreign_reject = True
                elif name == _AUTHORIZE:
                    calls_authorize = True
        if calls_foreign_reject:
            problems.append(
                f"{node.name}:{node.lineno} calls {_FOREIGN_REJECT} directly"
            )
        elif calls_authorize and _has_exists_404_gate(node):
            problems.append(
                f"{node.name}:{node.lineno} re-derives the exists-404 + "
                f"{_AUTHORIZE} preamble"
            )
    return problems


def test_no_api_module_re_derives_the_readonly_preamble() -> None:
    problems: list[str] = []
    for path in sorted(_API_ROOT.rglob("*.py")):
        if path.name == _OWNER_FILE:
            continue
        for problem in _preamble_violations(path.read_text(encoding="utf-8")):
            problems.append(f"{path.name}: {problem}")
    assert not problems, (
        "Authorize reads through _deps._authorize_read(session_id, user_id, "
        "srv); re-deriving the preamble per endpoint re-opens the ordering "
        f"drift class: {problems}"
    )


def test_owner_keeps_the_four_steps_in_order() -> None:
    """The owner itself must run validate -> foreign -> exists-404 -> authorize."""
    source = (_API_ROOT / _OWNER_FILE).read_text(encoding="utf-8")
    tree = ast.parse(source)
    owner = next(
        (
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == _OWNER
        ),
        None,
    )
    assert owner is not None, "_deps._authorize_read is the preamble owner"
    positions: list[tuple[str, int]] = []
    for child in ast.walk(owner):
        if isinstance(child, ast.Call):
            name = _call_name(child.func)
            if name in {
                "_validate_session_id",
                _FOREIGN_REJECT,
                "session_exists",
                _AUTHORIZE,
            }:
                positions.append((name, child.lineno))
    order = dict(positions)
    steps = ["_validate_session_id", _FOREIGN_REJECT, "session_exists", _AUTHORIZE]
    assert all(step in order for step in steps), positions
    linenos = [order[step] for step in steps]
    assert linenos == sorted(linenos), f"preamble steps out of order: {positions}"


@pytest.fixture(autouse=True)
def _reset_registry():
    deps._session_owners.clear()
    SessionManager.reset()
    yield
    deps._session_owners.clear()
    SessionManager.reset()


def _fake_srv(exists: bool, calls: list[str] | None = None) -> SimpleNamespace:
    def _session_exists(_sid: str) -> bool:
        if calls is not None:
            calls.append("session_exists")
        return exists

    return SimpleNamespace(
        SessionManager=SimpleNamespace(session_exists=_session_exists)
    )


def test_missing_session_is_404_and_never_claimed() -> None:
    with pytest.raises(HTTPException) as exc:
        deps._authorize_read("ghost-sid", "user-a", _fake_srv(exists=False))
    assert exc.value.status_code == 404
    assert "ghost-sid" not in deps._session_owners


def test_foreign_owner_is_rejected_before_the_existence_check() -> None:
    """A lying session_exists must not turn the foreign 403 into a 404 oracle."""
    deps._bind_session_owner("victim-sid", "user-a")
    with pytest.raises(HTTPException) as exc:
        deps._authorize_read("victim-sid", "user-b", _fake_srv(exists=False))
    assert exc.value.status_code == 403
    assert deps._session_owners["victim-sid"][0] == "user-a"


def test_live_unbound_session_is_403_without_claiming() -> None:
    SessionManager.init_session(session_id="orphan-sid")
    with pytest.raises(HTTPException) as exc:
        deps._authorize_read("orphan-sid", "user-a", _fake_srv(exists=True))
    assert exc.value.status_code == 403
    assert "orphan-sid" not in deps._session_owners


def test_owned_session_passes_and_the_registry_is_untouched() -> None:
    SessionManager.init_session(session_id="owned-sid")
    deps._bind_session_owner("owned-sid", "user-a")
    before = dict(deps._session_owners)
    deps._authorize_read("owned-sid", "user-a", _fake_srv(exists=True))
    assert deps._session_owners == before


def test_empty_id_is_rejected_before_any_lookup() -> None:
    calls: list[str] = []
    with pytest.raises(HTTPException) as exc:
        deps._authorize_read("", "user-a", _fake_srv(exists=True, calls=calls))
    assert exc.value.status_code == 400
    assert calls == []


def _git_show(spec: str) -> str:
    return subprocess.check_output(
        ["git", "show", spec], cwd=_ROOT, text=True, encoding="utf-8"
    )


def test_gate_rejects_the_real_second_copy() -> None:
    """The copied routes_session preamble (13154f1) must fail the detector."""
    old_source = _git_show("13154f1:src/api/routes_session.py")
    problems = _preamble_violations(old_source)
    assert any(_FOREIGN_REJECT in p for p in problems), problems


def test_gate_rejects_the_real_inline_copy() -> None:
    """The inline delete_session preamble (c8cc36e) must fail the detector."""
    old_source = _git_show("c8cc36e:src/api/routes_chat.py")
    problems = _preamble_violations(old_source)
    assert any("delete_session" in p for p in problems), problems


def test_gate_rejects_a_renamed_oracle_shaped_copy() -> None:
    """Dropping the foreign-reject step (the 403/404 oracle bug) still fails."""
    copied = textwrap.dedent("""\
        async def list_widgets(session_id, user_id):
            _validate_session_id(session_id)
            if not srv.SessionManager.session_exists(session_id):
                raise HTTPException(status_code=404, detail="missing")
            _authorize_session(session_id, user_id)
        """)
    problems = _preamble_violations(copied)
    assert any("list_widgets" in p for p in problems), problems


def test_query_prep_and_upload_shapes_are_not_flagged() -> None:
    """Authorize-without-exists-404 (query prep) and snapshot-exists (upload) pass."""
    query_prep = textwrap.dedent("""\
        def _prepare_query_session(srv, request, user_id, session_ctx):
            _validate_session_id(sid)
            _reject_session_mismatch(session_ctx, sid)
            _authorize_session(sid, user_id)
            _bind_session_owner(sid, user_id)
        """)
    upload_shape = textwrap.dedent("""\
        async def upload_document(session_id, user_id):
            _validate_session_id(session_id)
            _authorize_session(session_id, user_id)
            session_existed_before = bool(srv.SessionManager.session_exists(session_id))
        """)
    assert _preamble_violations(query_prep) == []
    assert _preamble_violations(upload_shape) == []
