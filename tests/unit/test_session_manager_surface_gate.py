"""SessionManager probes must not tolerate incomplete test doubles.

Three production fixes added ``getattr``/``callable`` fallbacks around
SessionManager methods because tests used partial fakes:

- ``91d03be`` tolerated a fake without ``session_exists`` in upload rollback;
- ``5e3f755`` tolerated a fake without ``delete`` for total_pages invalidation;
- ``1b2a8a7`` tolerated fakes without generation-turn refcounts.

The fallbacks hid missing double methods in production source, and five test
doubles subclassed ``MagicMock`` so any missing call returned a mock instead of
failing. This gate fails dynamic attribute probing of ``SessionManager`` in
``src/`` and ``MagicMock``/``Mock``-based ``SessionManager`` doubles in
``tests/``.

The class then recurred in a second shape the getattr detector could not see:
``try: SessionManager.<method>(...) except AttributeError: <fallback>`` —
``276d446`` (streaming_core generation capture), ``3d07d88`` (api _deps
generation/existence reads), ``4b58112`` (chat query lookup) and the
reference_plan prewarm guards all shipped an exception-form capability probe,
each silently skipping its guard against doubles missing
``get_session_generation``/``get_messages``/``session_exists``. The real
SessionManager never raises AttributeError from these classmethods, so the
handler exists only to tolerate incomplete test doubles. The detector below
fails that thin-probe shape in ``src/``; broad best-effort blocks (loops,
non-SessionManager calls in the body, re-raising handlers) are not probes and
stay allowed.
"""

from __future__ import annotations

import ast
import pathlib
import subprocess

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SRC_ROOT = _ROOT / "src"
_TESTS_ROOT = _ROOT / "tests"
_PROBE_FUNCS = {"getattr", "hasattr", "setattr", "delattr"}
_MOCK_BASES = {"MagicMock", "Mock", "NonCallableMock", "AsyncMock"}


def _sm_aliases(tree: ast.AST) -> set[str]:
    """Names bound to SessionManager by a ``core.session`` import or by
    direct assignment (``sm = SessionManager``), in this file."""
    aliases = {"SessionManager"}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "core.session":
            for alias in node.names:
                if alias.name == "SessionManager":
                    aliases.add(alias.asname or alias.name)
        elif isinstance(node, ast.Assign) and _is_sm_value(node.value, aliases):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    aliases.add(target.id)
    return aliases


def _is_sm_value(value: ast.AST, aliases: set[str]) -> bool:
    return _is_sm_ref(value, aliases)


def _is_sm_ref(node: ast.AST, aliases: set[str]) -> bool:
    if isinstance(node, ast.Name):
        return node.id in aliases
    if isinstance(node, ast.Attribute):
        return node.attr == "SessionManager" or _is_sm_ref(node.value, aliases)
    return False


def _session_manager_probes(source: str) -> list[str]:
    problems: list[str] = []
    tree = ast.parse(source)
    aliases = _sm_aliases(tree)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not (isinstance(func, ast.Name) and func.id in _PROBE_FUNCS):
            continue
        if not node.args or not _is_sm_ref(node.args[0], aliases):
            continue
        attr = ""
        if (
            len(node.args) >= 2
            and isinstance(node.args[1], ast.Constant)
            and isinstance(node.args[1].value, str)
        ):
            attr = f" {node.args[1].value!r}"
        problems.append(f"line {node.lineno}: {func.id}() probes SessionManager{attr}")
    return problems


def _mock_session_manager_doubles(source: str) -> list[str]:
    problems: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.ClassDef):
            continue
        if "SessionManager" not in node.name:
            continue
        for base in node.bases:
            base_name = None
            if isinstance(base, ast.Name):
                base_name = base.id
            elif isinstance(base, ast.Attribute):
                base_name = base.attr
            if base_name in _MOCK_BASES:
                problems.append(
                    f"line {node.lineno}: {node.name} subclasses {base_name}"
                )
    return problems


def _git_show(spec: str) -> str:
    return subprocess.check_output(
        ["git", "show", spec], cwd=_ROOT, text=True, encoding="utf-8"
    )


def _is_magicmock_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    return (isinstance(func, ast.Name) and func.id in _MOCK_BASES) or (
        isinstance(func, ast.Attribute) and func.attr in _MOCK_BASES
    )


def _session_manager_instance_mocks(source: str) -> list[str]:
    """Flag test doubles that stand in for SessionManager.

    Catches ``SessionManager = MagicMock()`` (rebinding the class name to a
    mock instance), since such a mock silently returns mocks instead of
    failing loudly on missing SessionManager methods.
    """
    problems: list[str] = []
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        if not _is_magicmock_call(node.value):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id == "SessionManager":
                problems.append(
                    f"line {node.lineno}: SessionManager rebound to MagicMock() "
                    "— use a plain SessionManager double instead"
                )
    return problems


# --- exception-form capability probes (try/except AttributeError) -----------
#
# The getattr detector above cannot see ``try: SessionManager.<method>(...)
# except AttributeError: <fallback>`` — the shape 276d446/3d07d88/4b58112 and
# the reference_plan prewarm guards shipped to tolerate doubles missing
# ``get_session_generation``/``get_messages``/``session_exists``. The real
# SessionManager never raises AttributeError from these classmethods, so a
# handler catching AttributeError around them exists only to hide a missing
# double method. A thin probe body (imports/assignments/returns/if, only
# SessionManager calls and safe builtins) is the fingerprint; broad
# best-effort blocks (loops, non-SessionManager calls, re-raising handlers)
# are not probes and stay allowed.

_SM_MODULE = "core.session"
_PROBE_SAFE_BUILTINS = {"int", "str", "float", "bool", "len", "min", "max", "abs"}
_THIN_PROBE_STMTS = (
    ast.Expr,
    ast.Assign,
    ast.AnnAssign,
    ast.Return,
    ast.Import,
    ast.ImportFrom,
    ast.If,
    ast.Pass,
)


def _is_sm_call(node: ast.AST, aliases: set[str]) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and _is_sm_ref(node.func.value, aliases)
    )


def _catches_attribute_error(handler: ast.ExceptHandler) -> bool:
    if handler.type is None:
        return False
    candidates = (
        handler.type.elts if isinstance(handler.type, ast.Tuple) else [handler.type]
    )
    return any(
        (isinstance(candidate, ast.Name) and candidate.id == "AttributeError")
        or (isinstance(candidate, ast.Attribute) and candidate.attr == "AttributeError")
        for candidate in candidates
    )


def _handler_reraises(handler: ast.ExceptHandler) -> bool:
    return any(isinstance(node, ast.Raise) for node in ast.walk(handler))


def _thin_probe_sm_names(body: list[ast.stmt], aliases: set[str]) -> list[str] | None:
    """SessionManager method names when ``body`` is a dedicated probe body.

    Returns ``None`` when the body does real work (any other statement kind,
    any non-SessionManager/non-builtin call), i.e. it is a best-effort block
    rather than a capability probe, or when it holds no SessionManager call.
    """
    sm_names: list[str] = []
    for stmt in body:
        if not isinstance(stmt, _THIN_PROBE_STMTS):
            return None
        for node in ast.walk(stmt):
            if not isinstance(node, ast.Call):
                continue
            if _is_sm_call(node, aliases):
                func = node.func
                sm_names.append(
                    func.attr if isinstance(func, ast.Attribute) else "<call>"
                )
            elif isinstance(node.func, ast.Name):
                if node.func.id not in _PROBE_SAFE_BUILTINS:
                    return None
            else:
                return None
    return sm_names or None


def _exception_form_probes(source: str) -> list[str]:
    problems: list[str] = []
    tree = ast.parse(source)
    aliases = _sm_aliases(tree)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Try):
            continue
        for handler in node.handlers:
            if not _catches_attribute_error(handler) or _handler_reraises(handler):
                continue
            sm_names = _thin_probe_sm_names(node.body, aliases)
            if not sm_names:
                continue
            problems.append(
                f"line {node.lineno}: try/except AttributeError fallback around "
                f"SessionManager call(s) {sm_names} — call the real surface "
                f"directly and complete the test doubles instead"
            )
    return problems


def test_src_never_probes_session_manager_surface() -> None:
    violations: list[str] = []
    for path in sorted(_SRC_ROOT.rglob("*.py")):
        rel = path.relative_to(_ROOT).as_posix()
        for problem in _session_manager_probes(path.read_text(encoding="utf-8")):
            violations.append(f"{rel}:{problem}")
    assert not violations, "SessionManager capability probes in src/:\n" + "\n".join(
        violations
    )


def test_session_manager_doubles_do_not_subclass_mocks() -> None:
    violations: list[str] = []
    for path in sorted(_TESTS_ROOT.rglob("*.py")):
        rel = path.relative_to(_ROOT).as_posix()
        for problem in _mock_session_manager_doubles(path.read_text(encoding="utf-8")):
            violations.append(f"{rel}:{problem}")
    assert not violations, "Mock-based SessionManager doubles in tests/:\n" + "\n".join(
        violations
    )


def test_src_never_rebinds_session_manager_to_mock() -> None:
    violations: list[str] = []
    for path in sorted(_TESTS_ROOT.rglob("*.py")):
        rel = path.relative_to(_ROOT).as_posix()
        for problem in _session_manager_instance_mocks(
            path.read_text(encoding="utf-8")
        ):
            violations.append(f"{rel}:{problem}")
    assert not violations, (
        "SessionManager rebound to MagicMock in tests/:\n" + "\n".join(violations)
    )


def test_session_manager_probes_catch_aliases() -> None:
    """``sm = SessionManager`` and module aliases cannot bypass the probe."""
    shapes = {
        "local alias": ("sm = SessionManager\nx = getattr(sm, 'session_exists')\n"),
        "module alias": (
            "from core import session as s\n"
            "x = getattr(s.SessionManager, 'session_exists')\n"
        ),
        "attribute alias": ("sm = SessionManager\nx = hasattr(sm, 'delete')\n"),
    }
    for name, source in shapes.items():
        assert _session_manager_probes(source), name


def test_session_manager_probes_spare_unrelated_names() -> None:
    """Names not bound to SessionManager stay clean."""
    clean = {
        "unrelated getattr": "x = getattr(obj, 'session_exists')\n",
        "session-free alias": "sm = object()\nx = getattr(sm, 'session_exists')\n",
        "non-probe call": "x = SessionManager.session_exists\n",
    }
    for name, source in clean.items():
        assert _session_manager_probes(source) == [], name


def test_session_manager_instance_mocks_caught() -> None:
    shapes = {
        "rebind class": "SessionManager = MagicMock()\n",
    }
    for name, source in shapes.items():
        assert _session_manager_instance_mocks(source), name


def test_session_manager_instance_mocks_spare_real_instances() -> None:
    clean = {
        "real instance": "sm = SessionManager()\n",
        "session var mock": "session_mgr = MagicMock()\n",
        "manager var mock": "doc_manager = MagicMock()\n",
        "unrelated mock": "mock = MagicMock()\n",
        "mock client": "client = MagicMock()\n",
    }
    for name, source in clean.items():
        assert _session_manager_instance_mocks(source) == [], name


def test_gate_rejects_real_pre_fix_session_manager_probes() -> None:
    old_rollback = _session_manager_probes(_git_show("91d03be:src/api/routes_docs.py"))
    old_delete = _session_manager_probes(_git_show("5e3f755:src/api/routes_docs.py"))
    old_streaming = _session_manager_probes(
        _git_show("1b2a8a7:src/ui/components/streaming.py")
    )
    assert any("'session_exists'" in problem for problem in old_rollback), old_rollback
    assert any("'delete'" in problem for problem in old_delete), old_delete
    assert any("'_acquire_generation_turn'" in problem for problem in old_streaming), (
        old_streaming
    )
    assert any("'_release_generation_turn'" in problem for problem in old_streaming), (
        old_streaming
    )
    assert any("'generation_turn_active'" in problem for problem in old_streaming), (
        old_streaming
    )


def test_gate_rejects_real_pre_fix_mock_session_manager_double() -> None:
    old_tests = _mock_session_manager_doubles(
        _git_show("977538b:tests/unit/test_streaming_contract.py")
    )
    assert any("MagicMock" in problem for problem in old_tests), old_tests


def test_src_never_wraps_session_manager_calls_in_attribute_error_fallbacks() -> None:
    violations: list[str] = []
    for path in sorted(_SRC_ROOT.rglob("*.py")):
        rel = path.relative_to(_ROOT).as_posix()
        for problem in _exception_form_probes(path.read_text(encoding="utf-8")):
            violations.append(f"{rel}:{problem}")
    assert not violations, (
        "Exception-form SessionManager capability probes in src/ (the "
        "getattr-probe class in a second shape — call the real surface "
        "directly and complete the doubles):\n" + "\n".join(violations)
    )


def test_gate_rejects_real_pre_fix_exception_form_probes() -> None:
    """Proof: the detector fails on the real revisions that shipped the shape."""
    streaming = _exception_form_probes(
        _git_show("276d446:src/ui/components/streaming_core.py")
    )
    assert any("get_session_generation" in problem for problem in streaming), streaming

    deps = _exception_form_probes(_git_show("3d07d88:src/api/_deps.py"))
    assert any("get_session_generation" in problem for problem in deps), deps
    assert any("session_exists" in problem for problem in deps), deps

    chat = _exception_form_probes(_git_show("4b58112:src/ui/components/chat.py"))
    assert any("get_messages" in problem for problem in chat), chat

    refs = _exception_form_probes(
        _git_show("2877862:src/ui/components/reference_plan.py")
    )
    assert any("get_session_generation" in problem for problem in refs), refs

    # Non-vacuity control: the broad best-effort block in the same pre-fix
    # reference_plan (loop + non-SessionManager calls in the body) must NOT be
    # flagged — only dedicated thin probes are.
    assert len(refs) == 1, refs
