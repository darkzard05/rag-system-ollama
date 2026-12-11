"""Release only the session reservation the handler observed.

Releasing ownership after an out-of-lock action recurred at four boundaries:
``delete_session`` (``74c4fde``), ``logout`` (``49361ac``), stale-reservation
cleanup (``b4e59df``), and the sweeper (``524be86``). Each handler read an
entry, acted outside ``_owners_lock``, then popped the id unconditionally; a
concurrent same-user rebind had refreshed the tuple, so the pop removed the
newer reservation and locked the owner out of their own session.

``_deps._release_session_owner`` is now the only release path: it
compare-and-pops the snapshot. This gate fails any direct mutation of
``_session_owners`` outside ``_deps.py`` and pins the snapshots used by the
two handlers that act outside the lock.
"""

from __future__ import annotations

import ast
import pathlib
import textwrap

from api import _deps as deps

_API_ROOT = pathlib.Path(__file__).resolve().parents[2] / "src" / "api"
_REGISTRY = "_session_owners"
_MUTATORS = {"pop", "clear", "update", "setdefault"}


class _OwnerMutationVisitor(ast.NodeVisitor):
    """Collect direct ``_session_owners`` mutations with their function."""

    def __init__(self) -> None:
        self._functions: list[str] = []
        self.problems: list[str] = []

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._functions.append(node.name)
        self.generic_visit(node)
        self._functions.pop()

    visit_AsyncFunctionDef = visit_FunctionDef

    def _record(self, node: ast.AST, what: str) -> None:
        owner = self._functions[-1] if self._functions else "<module>"
        self.problems.append(f"{owner}:{getattr(node, 'lineno', '?')} {what}")

    def visit_Assign(self, node: ast.Assign) -> None:
        for target in node.targets:
            if _is_registry_subscript(target):
                self._record(node, "assigns into _session_owners")
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if _is_registry_subscript(node.target):
            self._record(node, "assigns into _session_owners")
        self.generic_visit(node)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        if _is_registry_subscript(node.target):
            self._record(node, "assigns into _session_owners")
        self.generic_visit(node)

    def visit_Delete(self, node: ast.Delete) -> None:
        for target in node.targets:
            if _is_registry_subscript(target):
                self._record(node, "deletes from _session_owners")
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        if (
            isinstance(func, ast.Attribute)
            and isinstance(func.value, ast.Name)
            and func.value.id == _REGISTRY
            and func.attr in _MUTATORS
        ):
            self._record(node, f"calls _session_owners.{func.attr}")
        self.generic_visit(node)


def _is_registry_subscript(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Name)
        and node.value.id == _REGISTRY
    )


def _mutations(source: str) -> list[str]:
    visitor = _OwnerMutationVisitor()
    visitor.visit(ast.parse(source))
    return visitor.problems


def test_only_deps_mutates_the_owner_registry() -> None:
    problems: list[str] = []
    for path in _API_ROOT.rglob("*.py"):
        if path.name == "_deps.py":
            continue
        for problem in _mutations(path.read_text(encoding="utf-8")):
            problems.append(f"{path.name}: {problem}")
    assert not problems, (
        "Mutate ownership only through _deps helpers; release a reservation "
        "with _release_session_owner(session_id, snapshot) so a concurrent "
        f"rebind survives: {problems}"
    )


def test_release_keeps_a_newer_reservation() -> None:
    deps._session_owners.clear()
    try:
        deps._session_owners["sid"] = ("user-a", 1.0, 0)
        snapshot = deps._session_owner_entry("sid")
        # A concurrent same-user rebind refreshes the tuple.
        deps._session_owners["sid"] = ("user-a", 2.0, 0)
        assert deps._release_session_owner("sid", snapshot) is False
        assert deps._session_owners["sid"] == ("user-a", 2.0, 0)
    finally:
        deps._session_owners.clear()


def test_release_removes_the_observed_reservation() -> None:
    deps._session_owners.clear()
    try:
        deps._session_owners["sid"] = ("user-a", 1.0, 0)
        snapshot = deps._session_owner_entry("sid")
        assert deps._release_session_owner("sid", snapshot) is True
        assert "sid" not in deps._session_owners
    finally:
        deps._session_owners.clear()


def test_release_without_a_snapshot_is_a_noop() -> None:
    deps._session_owners.clear()
    try:
        deps._session_owners["sid"] = ("user-a", 1.0, 0)
        assert deps._release_session_owner("sid", None) is False
        assert "sid" in deps._session_owners
    finally:
        deps._session_owners.clear()


def test_handlers_release_the_snapshot_they_read() -> None:
    api_source = (_API_ROOT / "api_server.py").read_text(encoding="utf-8")
    chat_source = (_API_ROOT / "routes_chat.py").read_text(encoding="utf-8")
    assert "_release_session_owner(session_id, entry)" in api_source
    assert "_release_session_owner(session_id, _entry_before_delete)" in chat_source


def test_gate_rejects_the_pre_fix_release() -> None:
    old_logout = textwrap.dedent(
        """
        def logout():
            with _owners_lock:
                entry = _session_owners.get(session_id)
            if _session_owners.get(session_id) == entry:
                _session_owners.pop(session_id, None)
        """
    )
    old_delete = textwrap.dedent(
        """
        def delete_session():
            with _owners_lock:
                _session_owners.pop(session_id, None)
        """
    )
    assert _mutations(old_logout)
    assert _mutations(old_delete)
