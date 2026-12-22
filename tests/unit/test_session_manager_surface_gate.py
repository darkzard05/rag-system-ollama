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


def _is_session_manager_ref(node: ast.AST) -> bool:
    if isinstance(node, ast.Name):
        return node.id == "SessionManager"
    if isinstance(node, ast.Attribute):
        return node.attr == "SessionManager"
    return False


def _session_manager_probes(source: str) -> list[str]:
    problems: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not (isinstance(func, ast.Name) and func.id in _PROBE_FUNCS):
            continue
        if not node.args or not _is_session_manager_ref(node.args[0]):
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
