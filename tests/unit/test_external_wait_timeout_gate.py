"""Gate blocking subprocess, network, and process-wait calls behind timeout=.

Unbounded waits recurred across the codebase: FlashRank's model download used
``requests.get`` without a timeout (``6fad32e``), ci-parity preflight probes
and helper commands lacked subprocess timeouts (``0dc967e``), and cleanup
waits in scripts could block forever. Every blocking call must carry an
explicit ``timeout=`` so a hung child or peer fails loudly instead of wedging
the caller. Long-lived ``subprocess.Popen`` launches are intentionally exempt
as long as their ``wait``/``communicate`` calls are bounded.

The scan was widened after an audit found the shapes a name-literal-only
check misses — none of them exist in ``src/``/``scripts/`` at widening time,
so the widened scan still reports zero violations:

- ``asyncio.to_thread(<blocking ref>, ...)`` / ``loop.run_in_executor(...,
  <blocking ref>, ...)`` — the timeout must ride on the hand-off call,
- ``requests.Session()`` / ``httpx.Client()`` / ``httpx.AsyncClient()``
  method chains (a session constructed with a real timeout stays exempt —
  httpx applies client-level timeouts; requests sessions take none),
- ``timeout=None`` / all-``None`` tuples — the keyword is present but means
  "no timeout", which is exactly the mistake the gate exists to prevent.

Known limit: a session stashed in a variable (``s = requests.Session();
s.get(...)``) is not tracked — the direct chain is the copyable shape.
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
_SESSION_CONSTRUCTORS = frozenset({"Session", "Client", "AsyncClient"})


def _is_none_timeout(value: ast.expr) -> bool:
    """True for ``timeout=None`` and all-``None`` tuples (None == no timeout)."""
    if isinstance(value, ast.Constant) and value.value is None:
        return True
    if isinstance(value, ast.Tuple | ast.List):
        return bool(value.elts) and all(
            isinstance(e, ast.Constant) and e.value is None for e in value.elts
        )
    return False


def _has_real_timeout(node: ast.Call) -> bool:
    return any(
        kw.arg == "timeout" and not _is_none_timeout(kw.value) for kw in node.keywords
    )


def _is_blocking_ref(node: ast.AST) -> bool:
    """True for a bare requests/httpx/subprocess/urlopen call reference."""
    if isinstance(node, ast.Attribute):
        if isinstance(node.value, ast.Name):
            if node.value.id in _HTTP_ROOTS and node.attr in _HTTP_METHODS:
                return True
            if (
                node.value.id == "subprocess"
                and node.attr in _SUBPROCESS_BLOCKING_FUNCS
            ):
                return True
        if node.attr == "urlopen":
            return True
    return isinstance(node, ast.Name) and node.id == "urlopen"


def _wait_calls_missing_timeout(source: str) -> list[tuple[int, str]]:
    """Return ``(line, call)`` for blocking calls without a real ``timeout=``."""
    tree = ast.parse(source)
    missing: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        # Executor hand-offs: the timeout must ride on the hand-off call.
        if (
            isinstance(func, ast.Attribute)
            and isinstance(func.value, ast.Name)
            and func.value.id == "asyncio"
            and func.attr == "to_thread"
            and node.args
            and _is_blocking_ref(node.args[0])
            and not _has_real_timeout(node)
        ):
            missing.append((node.lineno, "asyncio.to_thread(<blocking call>)"))
            continue
        if (
            isinstance(func, ast.Attribute)
            and func.attr == "run_in_executor"
            and len(node.args) >= 2
            and _is_blocking_ref(node.args[1])
            and not _has_real_timeout(node)
        ):
            missing.append((node.lineno, "run_in_executor(<blocking call>)"))
            continue
        if _has_real_timeout(node):
            continue
        kind: str | None = None
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
            if (
                func.value.id == "subprocess"
                and func.attr in _SUBPROCESS_BLOCKING_FUNCS
            ):
                kind = f"subprocess.{func.attr}(...)"
            elif func.value.id in _HTTP_ROOTS and func.attr in _HTTP_METHODS:
                kind = f"{func.value.id}.{func.attr}(...)"
        if (isinstance(func, ast.Attribute) and func.attr == "urlopen") or (
            isinstance(func, ast.Name) and func.id == "urlopen"
        ):
            kind = "urlopen(...)"
        if isinstance(func, ast.Attribute) and func.attr in _WAIT_METHODS:
            kind = f".{func.attr}(...)"
        # Session/Client chains: requests.Session().get(...) and friends.
        if (
            kind is None
            and isinstance(func, ast.Attribute)
            and func.attr in _HTTP_METHODS
        ):
            ctor = func.value
            if (
                isinstance(ctor, ast.Call)
                and isinstance(ctor.func, ast.Attribute)
                and isinstance(ctor.func.value, ast.Name)
                and ctor.func.value.id in _HTTP_ROOTS
                and ctor.func.attr in _SESSION_CONSTRUCTORS
                # httpx Client(timeout=...) bounds every request it makes.
                and not _has_real_timeout(ctor)
            ):
                kind = f"{ctor.func.value.id}.{ctor.func.attr}().{func.attr}(...)"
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


@pytest.mark.parametrize(
    ("source", "expected_kind"),
    [
        # Executor hand-off wrapping a blocking call without a timeout.
        (
            "asyncio.to_thread(requests.get, url)\n",
            "asyncio.to_thread(<blocking call>)",
        ),
        (
            "loop.run_in_executor(None, subprocess.run, cmd)\n",
            "run_in_executor(<blocking call>)",
        ),
        # Direct session/client chains (requests sessions take no ctor timeout).
        ("requests.Session().get(url)\n", "requests.Session().get(...)"),
        (
            "httpx.AsyncClient().post(url)\n",
            "httpx.AsyncClient().post(...)",
        ),
        # timeout= present but meaning "no timeout".
        ("requests.get(url, timeout=None)\n", "requests.get(...)"),
        (
            "subprocess.run(cmd, timeout=(None, None))\n",
            "subprocess.run(...)",
        ),
        ("proc.communicate(timeout=None)\n", ".communicate(...)"),
    ],
)
def test_widened_shapes_are_rejected(source: str, expected_kind: str) -> None:
    kinds = [kind for _line, kind in _wait_calls_missing_timeout(source)]
    assert expected_kind in kinds, (source, kinds)


def test_widened_shapes_keep_bounded_calls_clean() -> None:
    clean = [
        # The timeout rides on the hand-off call.
        "asyncio.to_thread(requests.get, url, timeout=5)\n",
        # httpx client-level timeouts bound every request the client makes.
        "httpx.Client(timeout=5).get(url)\n",
        # A partially bounded tuple still bounds the call.
        "requests.get(url, timeout=(5, None))\n",
        # Non-blocking references are untouched.
        "asyncio.to_thread(ranker.rerank, request)\n",
        "asyncio.to_thread(embedder.embed_query, text)\n",
    ]
    for source in clean:
        assert _wait_calls_missing_timeout(source) == [], source
