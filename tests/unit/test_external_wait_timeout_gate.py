"""Gate blocking subprocess, network, and process-wait calls behind timeout=.

Unbounded waits recurred across the codebase: FlashRank's model download used
``requests.get`` without a timeout (``6fad32e``), ci-parity preflight probes
and helper commands lacked subprocess timeouts (``0dc967e``), and cleanup
waits in scripts could block forever. Every blocking call must carry an
explicit ``timeout=`` so a hung child or peer fails loudly instead of wedging
the caller. Long-lived ``subprocess.Popen`` launches are intentionally exempt
as long as their ``wait``/``communicate`` calls are bounded.
"""

from __future__ import annotations

import ast
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

_SUBPROCESS_BLOCKING_FUNCS = frozenset({"run", "check_output", "check_call", "call"})
_HTTP_METHODS = frozenset(
    {"get", "post", "put", "delete", "patch", "head", "options", "request", "stream"}
)
_HTTP_ROOTS = frozenset({"requests", "httpx"})
_WAIT_METHODS = frozenset({"wait", "communicate"})


def _wait_calls_missing_timeout(source: str) -> list[tuple[int, str]]:
    """Return ``(line, call)`` for blocking calls without a ``timeout=`` kwarg."""
    tree = ast.parse(source)
    missing: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        has_timeout = any(kw.arg == "timeout" for kw in node.keywords)
        if has_timeout:
            continue
        func = node.func
        kind: str | None = None
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
            if (
                func.value.id == "subprocess"
                and func.attr in _SUBPROCESS_BLOCKING_FUNCS
            ):
                kind = f"subprocess.{func.attr}(...)"
            elif func.value.id in _HTTP_ROOTS and func.attr in _HTTP_METHODS:
                kind = f"{func.value.id}.{func.attr}(...)"
        if isinstance(func, ast.Attribute) and func.attr == "urlopen":
            kind = "urlopen(...)"
        elif isinstance(func, ast.Name) and func.id == "urlopen":
            kind = "urlopen(...)"
        if isinstance(func, ast.Attribute) and func.attr in _WAIT_METHODS:
            kind = f".{func.attr}(...)"
        if kind is not None:
            missing.append((node.lineno, kind))
    return missing


def _gate_roots() -> tuple[Path, ...]:
    return (ROOT / "src", ROOT / "scripts")


def test_blocking_calls_specify_explicit_timeout() -> None:
    violations: list[str] = []
    for root in _gate_roots():
        for path in sorted(root.rglob("*.py")):
            rel = path.relative_to(ROOT).as_posix()
            if rel.startswith("scripts/archive/"):
                continue
            source = path.read_text(encoding="utf-8")
            found = _wait_calls_missing_timeout(source)
            if found:
                detail = ", ".join(f"line {n}: {kind}" for n, kind in found)
                violations.append(f"{rel}: {detail}")
    assert not violations, (
        "Blocking subprocess/network/process-wait call without timeout= found:\n"
        + "\n".join(f"  - {v}" for v in violations)
        + "\nFix: pass an explicit timeout=... argument."
    )


@pytest.mark.parametrize(
    ("revision", "path", "expected_kind"),
    [
        # Unbounded requests.get/post in the old API debug script.
        ("2b8829b", "scripts/debug_api_streaming.py", "requests.get(...)"),
        # Unbounded subprocess.run in the old engine comparison script.
        (
            "292c827",
            "scripts/compare_all_engines.py",
            "subprocess.run(...)",
        ),
        # Unbounded preflight/helper subprocess.run calls in ci_parity.
        (
            "0dc967e^",
            "scripts/maintenance/ci_parity.py",
            "subprocess.run(...)",
        ),
        # Unbounded process.wait() in the visual QA script.
        (
            "38cae9f",
            "scripts/visual_qa_automation.py",
            ".wait(...)",
        ),
        # Unbounded helper subprocess.run calls in maintenance scripts.
        (
            "38cae9f",
            "scripts/gate_tail.py",
            "subprocess.run(...)",
        ),
        (
            "38cae9f",
            "scripts/maintenance/capture_readme_shots.py",
            "subprocess.run(...)",
        ),
    ],
)
def test_timeout_gate_catches_real_pre_fix_sources(
    revision: str, path: str, expected_kind: str
) -> None:
    source = subprocess.run(
        ["git", "show", f"{revision}:{path}"],
        cwd=str(ROOT),
        capture_output=True,
        check=True,
    ).stdout.decode("utf-8")
    kinds = [kind for _line, kind in _wait_calls_missing_timeout(source)]
    assert expected_kind in kinds, (
        f"expected {expected_kind!r} in {revision}:{path}, got {kinds}"
    )
