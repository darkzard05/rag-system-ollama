"""Pin single-source session-id canonicalization and context ownership.

Session ids were canonicalized one boundary at a time (``ecb660f`` string
form, ``bfb9cc9`` read/lock paths, ``b3f50f7`` registry maps and delete
window, ``601f7d1`` falsy explicit ids), while inline ``isinstance``/``str``
coercions and raw ``_session_id_var.set`` calls kept reappearing in newer
paths. Any raw write splits state from the same logical id used elsewhere.

This gate enforces three structural invariants in ``core/session/manager.py``:
- Session-id identity coercion exists only in ``_canonical_sid``.
- ``_session_id_var`` is written only by ``_remember_context_sid``, which
  canonicalizes through ``_canonical_sid``.
- Every function taking a ``sid``/``session_id`` parameter that touches a
  session registry canonicalizes/resolves it first.

It runs locally and in CI as part of ``pytest tests/unit``.
"""

from __future__ import annotations

import ast
import importlib
import pathlib

import pytest

from core.session import SessionManager

_MANAGER = importlib.import_module("core.session.manager")
_SOURCE_PATH = pathlib.Path(_MANAGER.__file__)
_REGISTRIES = (
    "_fallback_sessions",
    "_session_locks",
    "_session_generations",
    "_active_turn_counts",
    "_cleared_build_tokens",
    "_deleting_sessions",
)
_SID_NAMES = {"sid", "session_id"}
_OWNER_CANONICAL = "_canonical_sid"
_OWNER_CONTEXT_WRITE = "_remember_context_sid"


def _iter_functions(tree: ast.AST) -> list[ast.FunctionDef | ast.AsyncFunctionDef]:
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]


def _is_sid_name(node: ast.AST) -> bool:
    return isinstance(node, ast.Name) and node.id in _SID_NAMES


def _identity_coercion_sites(source: str) -> list[str]:
    """Inline ``isinstance(sid, str)`` / ``str(sid)`` outside the owner."""
    tree = ast.parse(source)
    problems: list[str] = []
    for fn in _iter_functions(tree):
        if fn.name == _OWNER_CANONICAL:
            continue
        for node in ast.walk(fn):
            if not isinstance(node, ast.Call):
                continue
            if (
                isinstance(node.func, ast.Name)
                and node.func.id == "str"
                and node.args
                and _is_sid_name(node.args[0])
            ):
                problems.append(f"{fn.name}:{node.lineno}: str(sid)")
            if (
                isinstance(node.func, ast.Name)
                and node.func.id == "isinstance"
                and len(node.args) >= 2
                and _is_sid_name(node.args[0])
                and isinstance(node.args[1], ast.Name)
                and node.args[1].id == "str"
            ):
                problems.append(f"{fn.name}:{node.lineno}: isinstance(sid, str)")
    return problems


def _context_writer_functions(source: str) -> list[str]:
    """Functions that call ``_session_id_var.set``."""
    tree = ast.parse(source)
    found: list[str] = []
    for fn in _iter_functions(tree):
        for node in ast.walk(fn):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "set"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "_session_id_var"
            ):
                found.append(fn.name)
    return sorted(set(found))


def _entry_canonicalization_gaps(source: str) -> list[str]:
    """Functions taking sid/session_id that touch a registry without canonicalizing."""
    tree = ast.parse(source)
    gaps: list[str] = []
    for fn in _iter_functions(tree):
        params = {
            arg.arg
            for arg in (
                *fn.args.posonlyargs,
                *fn.args.args,
                *fn.args.kwonlyargs,
            )
        }
        if not (params & _SID_NAMES):
            continue
        touches_registry = any(
            isinstance(node, ast.Attribute) and node.attr in _REGISTRIES
            for node in ast.walk(fn)
        )
        if not touches_registry:
            continue
        canonicalizes = any(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in {_OWNER_CANONICAL, "_resolve_sid"}
            for node in ast.walk(fn)
        )
        if not canonicalizes:
            gaps.append(fn.name)
    return gaps


def test_session_id_identity_coercion_has_one_owner() -> None:
    source = _SOURCE_PATH.read_text(encoding="utf-8")
    problems = _identity_coercion_sites(source)
    assert not problems, (
        "Canonicalize session ids only through SessionManager._canonical_sid; "
        f"inline isinstance/str coercion reopens the split-identity class: {problems}"
    )


def test_context_var_has_one_canonical_writer() -> None:
    source = _SOURCE_PATH.read_text(encoding="utf-8")
    writers = _context_writer_functions(source)
    assert writers == [_OWNER_CONTEXT_WRITE], (
        "_session_id_var must be written only by _remember_context_sid so every "
        f"path stores the canonical string id: {writers}"
    )
    tree = ast.parse(source)
    owner = next(fn for fn in _iter_functions(tree) if fn.name == _OWNER_CONTEXT_WRITE)
    owner_calls_canonical = any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == _OWNER_CANONICAL
        for node in ast.walk(owner)
    )
    assert owner_calls_canonical, "_remember_context_sid must use _canonical_sid"


def test_sid_entrypoints_canonicalize_before_registry_access() -> None:
    source = _SOURCE_PATH.read_text(encoding="utf-8")
    gaps = _entry_canonicalization_gaps(source)
    assert not gaps, (
        "Functions that take session_id/sid and touch a session registry must "
        f"canonicalize/resolve the id first: {gaps}"
    )


@pytest.fixture(autouse=True)
def _reset_session_manager():
    SessionManager.reset()
    yield
    SessionManager.reset()


def test_non_string_ids_resolve_to_one_session() -> None:
    SessionManager.set("k", "v", session_id=7)  # type: ignore[arg-type]
    assert SessionManager.session_exists(7)  # type: ignore[arg-type]
    assert SessionManager.session_exists("7")
    assert SessionManager.get("k", session_id="7") == "v"
    assert SessionManager.delete_session(7) is True  # type: ignore[arg-type]
    assert not SessionManager.session_exists("7")


def test_falsy_explicit_id_gets_its_own_canonical_session() -> None:
    SessionManager.set_session_id("ctx")
    SessionManager.set("who", "ctx", session_id="ctx")
    SessionManager.set("who", "zero", session_id=0)  # type: ignore[arg-type]
    SessionManager.set("who", "false", session_id=False)  # type: ignore[arg-type]
    assert SessionManager.get("who", session_id="ctx") == "ctx"
    assert SessionManager.get("who", session_id="0") == "zero"
    assert SessionManager.get("who", session_id=False) == "false"  # type: ignore[arg-type]
    assert SessionManager.session_exists(0)  # type: ignore[arg-type]
    assert SessionManager.session_exists(False)  # type: ignore[arg-type]
    assert SessionManager.session_exists("False")


def test_set_and_get_session_id_canonicalize_non_strings() -> None:
    SessionManager.set_session_id(42)  # type: ignore[arg-type]
    assert SessionManager.get_session_id() == "42"

    token = _MANAGER._session_id_var.set(99)
    try:
        assert SessionManager.get_session_id() == "99"
    finally:
        _MANAGER._session_id_var.reset(token)


def test_peek_lock_treats_non_string_id_as_its_string_form() -> None:
    SessionManager.set("k", "v", session_id="7")
    lock = SessionManager._acquire_lock("7")
    assert SessionManager._peek_lock(7) is lock  # type: ignore[arg-type]


def test_gate_rejects_the_pre_fix_inline_canonicalization() -> None:
    old = (
        "def set_session_id(session_id):\n"
        "    _session_id_var.set(\n"
        "        session_id if isinstance(session_id, str) else str(session_id)\n"
        "    )\n"
        "def _get_state(cls, session_id=None):\n"
        "    sid = session_id or cls.get_session_id()\n"
        "    if not isinstance(sid, str):\n"
        "        sid = str(sid)\n"
        "    return cls._fallback_sessions.get(sid)\n"
        "def session_exists(cls, session_id):\n"
        "    if not isinstance(session_id, str):\n"
        "        session_id = str(session_id)\n"
        "    return session_id in cls._fallback_sessions\n"
    )
    assert _identity_coercion_sites(old)
    assert _context_writer_functions(old) == ["set_session_id"]
    assert set(_entry_canonicalization_gaps(old)) == {
        "_get_state",
        "session_exists",
    }
