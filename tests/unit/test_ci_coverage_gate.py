"""Gate: every test file is wired into at least one ci_parity CI group.

A test file that exists but is referenced by no ci_parity group is never run
in CI, so regressions in the code it covers slip through unnoticed. The class
recurred: ``c7c46a0`` had to promote two orphaned integration tests
(verify_a and the streaming empty-body contract — "These were in no CI
group"), and three test files sat at the ``tests/`` root
(``test_ui_bridge``, ``test_loop_independence``,
``test_p0_1_pdf_handle_leak``) where ci_parity — which runs ``tests/unit/``
plus explicit integration/stability/e2e lists — never collected them. They
are now wired in: the two fast mock-based files moved to ``tests/unit/``
(push-gated) and the heavy leak/stress file to the nightly
``tests/stability/`` (its FD/memory thresholds would be flaky as a push
gate).

This gate scans ``tests/**/test_*.py`` and asserts every file maps to a
ci_parity group (the ``tests/unit/`` directory, ``GATING_INTEGRATION_FILES``,
``REAL_MODEL_FILES``, or an ``EXTENDED_PATHS`` prefix); anything else needs a
reasoned ``_EXCLUSIONS`` entry. The uncovered-path logic is proven
non-vacuous against the real pre-move orphan path.
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys
from types import ModuleType

ROOT = pathlib.Path(__file__).resolve().parents[2]
TESTS = ROOT / "tests"
CI_PY = ROOT / "scripts" / "maintenance" / "ci_parity.py"


def _load_ci_parity() -> ModuleType:
    spec = importlib.util.spec_from_file_location("_ci_coverage_gate_parity", CI_PY)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


ci_parity = _load_ci_parity()

# Test files intentionally not wired into any CI group. Every entry must carry
# a reason (the dict value). Empty = every test file must be covered.
_EXCLUSIONS: dict[str, str] = {}


def _is_covered(rel: str) -> bool:
    """True when a tests/-relative path runs in at least one ci_parity group.

    Mirrors how ci_parity collects tests: the ``unit+coverage`` step runs
    ``pytest tests/unit/`` (whole directory); the ``integration`` step runs
    ``GATING_INTEGRATION_FILES``; ``real`` runs ``REAL_MODEL_FILES``;
    ``extended`` runs the ``EXTENDED_PATHS`` (directory prefixes or exact
    files).
    """
    if rel.startswith("tests/unit/"):
        return True
    if rel in ci_parity.GATING_INTEGRATION_FILES:
        return True
    if rel in ci_parity.REAL_MODEL_FILES:
        return True
    for ext in ci_parity.EXTENDED_PATHS:
        if rel == ext or rel.startswith(ext + "/"):
            return True
    return False


def _uncovered(test_paths: list[str]) -> list[str]:
    return [p for p in test_paths if p not in _EXCLUSIONS and not _is_covered(p)]


def test_all_test_files_are_wired_into_a_ci_group() -> None:
    """No test file may sit outside every ci_parity group (dead in CI)."""
    paths = sorted(p.relative_to(ROOT).as_posix() for p in TESTS.rglob("test_*.py"))
    uncovered = _uncovered(paths)
    assert uncovered == [], (
        "test files not run by any CI group (wire them into tests/unit/, "
        "GATING_INTEGRATION_FILES, REAL_MODEL_FILES, or EXTENDED_PATHS, or add "
        "a reasoned _EXCLUSIONS entry): " + ", ".join(uncovered)
    )


def test_coverage_logic_flags_unwired_paths() -> None:
    """Non-vacuity: the real pre-move orphan path and a synthetic one are
    flagged; wired paths (unit dir, extended, gating) are not."""
    flagged = _uncovered(
        [
            "tests/test_loop_independence.py",  # the real orphan (pre-move, root)
            "tests/some_random_dir/test_x.py",  # synthetic uncovered path
            "tests/unit/test_ui_bridge.py",  # covered (unit directory)
            "tests/stability/test_p0_1_pdf_handle_leak.py",  # covered (extended)
            "tests/integration/test_rag_integration.py",  # covered (gating)
        ]
    )
    assert flagged == [
        "tests/test_loop_independence.py",
        "tests/some_random_dir/test_x.py",
    ]
