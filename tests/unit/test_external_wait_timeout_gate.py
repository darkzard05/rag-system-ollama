"""Gate blocking subprocess, network, and process-wait calls behind timeout=.

Unbounded waits recurred across the codebase: FlashRank's model download used
``requests.get`` without a timeout (``6fad32e``), ci-parity preflight probes
and helper commands lacked subprocess timeouts (``0dc967e``), and cleanup
waits in scripts could block forever. Every blocking call must carry an
explicit ``timeout=`` so a hung child or peer fails loudly instead of wedging
the caller. Long-lived ``subprocess.Popen`` launches are intentionally exempt
as long as their ``wait``/``communicate`` calls are bounded.

The scan resolves import aliases, ``from X import name`` bare names,
``getattr(...)`` references, local callable/session aliases, and session
variables (including ``with ... as s``), so renamed or indirect calls cannot
bypass the gate:

- ``asyncio.to_thread(<blocking ref>, ...)`` / ``loop.run_in_executor(...,
  <blocking ref>, ...)`` — the timeout must ride on the hand-off call,
- ``requests.Session()`` / ``httpx.Client()`` / ``httpx.AsyncClient()``
  method chains and locally assigned session variables (a session constructed
  with a real timeout stays exempt — httpx applies client-level timeouts;
  requests sessions take none),
- ``timeout=None`` / all-``None`` tuples — the keyword is present but means
  "no timeout", which is exactly the mistake the gate exists to prevent.

Remaining known limit: a session created and returned by another function is
not tracked across function boundaries; only local constructors/aliases and
``with`` targets are.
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
_SESSION_CONSTRUCTORS = frozenset({"Session", "Client", "AsyncClient", "session"})


class _Env:
    """Alias environment for one scope: modules, callables, ctors, sessions."""

    def __init__(
        self,
        modules: dict[str, str] | None = None,
        callables: dict[str, tuple[str, str]] | None = None,
        constructors: dict[str, tuple[str, str]] | None = None,
        sessions: dict[str, tuple[str, str]] | None = None,
    ) -> None:
        self.modules = dict(modules or {})
        self.callables = dict(callables or {})
        self.constructors = dict(constructors or {})
        self.sessions = dict(sessions or {})

    def copy(self) -> _Env:
        return _Env(self.modules, self.callables, self.constructors, self.sessions)


def _default_env() -> _Env:
    return _Env(
        modules={
            "requests": "requests",
            "httpx": "httpx",
            "subprocess": "subprocess",
            "asyncio": "asyncio",
        }
    )


def _canonical_module(name: str) -> str | None:
    if name in {"requests", "httpx", "subprocess", "asyncio"}:
        return name
    if name == "urllib" or name.startswith("urllib."):
        return "urllib"
    return None


def _is_dead_test(test: ast.expr) -> bool:
    return isinstance(test, ast.Constant) and not test.value


def _scope_parts(scope: ast.AST) -> tuple[list[ast.AST], list[ast.AST]]:
    """Return own live nodes (nested scopes excluded) and child scopes."""
    own: list[ast.AST] = []
    children: list[ast.AST] = []

    def visit(current: ast.AST) -> None:
        if current is not scope and isinstance(
            current, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
        ):
            if not isinstance(current, ast.Lambda):
                children.append(current)
            return
        if isinstance(current, ast.If) and _is_dead_test(current.test):
            for child in current.orelse:
                visit(child)
            return
        if isinstance(current, ast.While) and _is_dead_test(current.test):
            for child in current.orelse:
                visit(child)
            return
        if current is not scope:
            own.append(current)
        for child in ast.iter_child_nodes(current):
            visit(child)

    visit(scope)
    return own, children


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


def _module_ref(expr: ast.AST, env: _Env) -> str | None:
    if isinstance(expr, ast.Name):
        return env.modules.get(expr.id)
    if isinstance(expr, ast.Attribute) and expr.attr == "request":
        return _module_ref(expr.value, env)
    if (
        isinstance(expr, ast.Call)
        and isinstance(expr.func, ast.Name)
        and expr.func.id == "__import__"
        and expr.args
        and isinstance(expr.args[0], ast.Constant)
        and isinstance(expr.args[0].value, str)
    ):
        return _canonical_module(expr.args[0].value)
    return None


def _getattr_ref(base: ast.AST, member: str, env: _Env) -> tuple[str, ...] | None:
    module = _module_ref(base, env)
    if module is not None:
        if module in _HTTP_ROOTS and member in _SESSION_CONSTRUCTORS:
            return ("ctor", module, member)
        return _member_from_module(module, member)
    session = _session_of_expr(base, env)
    if session is not None and member in _HTTP_METHODS:
        root, ctor = session
        return ("callable", f"session:{root}:{ctor}", member)
    if member == "urlopen":
        return ("callable", "urlopen", "")
    return None


def _member_from_module(module: str, member: str) -> tuple[str, ...] | None:
    if module == "subprocess" and member in _SUBPROCESS_BLOCKING_FUNCS:
        return ("callable", "subprocess", member)
    if module in _HTTP_ROOTS and member in _HTTP_METHODS:
        return ("callable", module, member)
    if module in _HTTP_ROOTS and member in _SESSION_CONSTRUCTORS:
        return ("ctor", module, member)
    if module == "asyncio" and member == "to_thread":
        return ("callable", "asyncio", "to_thread")
    if member == "urlopen":
        return ("callable", "urlopen", "")
    return None


def _member_ref(expr: ast.AST, env: _Env) -> tuple[str, ...] | None:
    """Resolve ``expr`` to a callable/ctor descriptor under ``env``."""
    if isinstance(expr, ast.Name):
        if expr.id in env.callables:
            root, member = env.callables[expr.id]
            return ("callable", root, member)
        if expr.id in env.constructors:
            root, ctor = env.constructors[expr.id]
            return ("ctor", root, ctor)
        if expr.id == "urlopen":
            return ("callable", "urlopen", "")
        return None
    if isinstance(expr, ast.Attribute):
        module = _module_ref(expr.value, env)
        if module is not None:
            return _member_from_module(module, expr.attr)
        session = _session_of_expr(expr.value, env)
        if session is not None and expr.attr in _HTTP_METHODS:
            root, ctor = session
            return ("callable", f"session:{root}:{ctor}", expr.attr)
        if expr.attr == "urlopen":
            return ("callable", "urlopen", "")
        return None
    if (
        isinstance(expr, ast.Call)
        and isinstance(expr.func, ast.Name)
        and expr.func.id == "getattr"
        and len(expr.args) >= 2
        and isinstance(expr.args[1], ast.Constant)
        and isinstance(expr.args[1].value, str)
    ):
        return _getattr_ref(expr.args[0], expr.args[1].value, env)
    return None


def _is_session_ctor_call(expr: ast.AST, env: _Env) -> tuple[str, str] | None:
    if not isinstance(expr, ast.Call):
        return None
    ref = _member_ref(expr.func, env)
    if ref is not None and ref[0] == "ctor":
        return ref[1], ref[2]
    return None


def _session_of_expr(expr: ast.AST, env: _Env) -> tuple[str, str] | None:
    if isinstance(expr, ast.Name):
        return env.sessions.get(expr.id)
    ctor = _is_session_ctor_call(expr, env)
    if ctor is not None and not _has_real_timeout(expr):
        return ctor
    return None


def _apply_imports(nodes: list[ast.AST], env: _Env) -> None:
    for node in nodes:
        if isinstance(node, ast.Import):
            for alias in node.names:
                canonical = _canonical_module(alias.name)
                if canonical is None:
                    continue
                local = alias.asname or alias.name.split(".")[0]
                env.modules[local] = canonical
        elif isinstance(node, ast.ImportFrom):
            canonical = _canonical_module(node.module or "")
            if canonical is None:
                continue
            for alias in node.names:
                if alias.name == "*":
                    continue
                local = alias.asname or alias.name
                ref = _member_from_module(canonical, alias.name)
                if ref is None:
                    continue
                if ref[0] == "ctor":
                    env.constructors[local] = (ref[1], ref[2])
                elif ref[0] == "callable":
                    env.callables[local] = (ref[1], ref[2])


def _iter_assignments(node: ast.AST):
    if isinstance(node, ast.Assign):
        yield node.targets, node.value
    elif isinstance(node, (ast.AnnAssign, ast.NamedExpr)) and node.value is not None:
        yield [node.target], node.value


def _with_session_targets(nodes: list[ast.AST], env: _Env) -> None:
    for node in nodes:
        if not isinstance(node, ast.With):
            continue
        for item in node.items:
            if item.optional_vars is None:
                continue
            session = _session_of_expr(item.context_expr, env)
            if session is None:
                continue
            target = item.optional_vars
            if isinstance(target, ast.Name):
                env.sessions[target.id] = session
            elif isinstance(target, (ast.Tuple, ast.List)):
                for elt in target.elts:
                    if isinstance(elt, ast.Name):
                        env.sessions[elt.id] = session


def _apply_aliases(nodes: list[ast.AST], env: _Env) -> None:
    for _ in range(8):
        before = (
            dict(env.modules),
            dict(env.callables),
            dict(env.constructors),
            dict(env.sessions),
        )
        for node in nodes:
            for targets, value in _iter_assignments(node):
                names = [
                    target.id for target in targets if isinstance(target, ast.Name)
                ]
                if not names:
                    continue
                module = _module_ref(value, env)
                ref = _member_ref(value, env)
                session = _session_of_expr(value, env)
                for name in names:
                    if module is not None:
                        env.modules[name] = module
                    if ref is not None:
                        if ref[0] == "ctor":
                            env.constructors[name] = (ref[1], ref[2])
                        elif ref[0] == "callable":
                            env.callables[name] = (ref[1], ref[2])
                    if session is not None:
                        env.sessions[name] = session
        _with_session_targets(nodes, env)
        after = (
            env.modules,
            env.callables,
            env.constructors,
            env.sessions,
        )
        if after == before:
            break


def _is_blocking_ref(node: ast.AST, env: _Env) -> bool:
    """True for a requests/httpx/subprocess/urlopen/process-wait reference."""
    ref = _member_ref(node, env)
    if ref is not None and ref[0] == "callable":
        root, member = ref[1], ref[2]
        if root == "subprocess" and member in _SUBPROCESS_BLOCKING_FUNCS:
            return True
        if root in _HTTP_ROOTS and member in _HTTP_METHODS:
            return True
        if root == "urlopen":
            return True
        if root.startswith("session:") and member in _HTTP_METHODS:
            return True
    return isinstance(node, ast.Attribute) and node.attr in _WAIT_METHODS


def _call_kind(call: ast.Call, env: _Env) -> str | None:
    func = call.func
    if isinstance(func, ast.Attribute) and func.attr in _WAIT_METHODS:
        return f".{func.attr}(...)"
    ref = _member_ref(func, env)
    if ref is None:
        return None
    if ref[0] == "callable":
        root, member = ref[1], ref[2]
        if root == "subprocess" and member in _SUBPROCESS_BLOCKING_FUNCS:
            return f"subprocess.{member}(...)"
        if root in _HTTP_ROOTS and member in _HTTP_METHODS:
            return f"{root}.{member}(...)"
        if root == "urlopen" and member == "":
            return "urlopen(...)"
        if root.startswith("session:") and member in _HTTP_METHODS:
            _, session_root, ctor = root.split(":", 2)
            return f"{session_root}.{ctor}().{member}(...)"
    return None


def _is_to_thread_ref(func: ast.AST, env: _Env) -> bool:
    ref = _member_ref(func, env)
    return ref is not None and ref[:3] == ("callable", "asyncio", "to_thread")


def _check_call(node: ast.Call, env: _Env, missing: list[tuple[int, str]]) -> None:
    if _has_real_timeout(node):
        return
    if (
        _is_to_thread_ref(node.func, env)
        and node.args
        and _is_blocking_ref(node.args[0], env)
    ):
        missing.append((node.lineno, "asyncio.to_thread(<blocking call>)"))
        return
    if (
        isinstance(node.func, ast.Attribute)
        and node.func.attr == "run_in_executor"
        and len(node.args) >= 2
        and _is_blocking_ref(node.args[1], env)
    ):
        missing.append((node.lineno, "run_in_executor(<blocking call>)"))
        return
    kind = _call_kind(node, env)
    if kind is not None:
        missing.append((node.lineno, kind))


def _analyze_scope(
    scope: ast.AST, base_env: _Env, missing: list[tuple[int, str]]
) -> None:
    own, children = _scope_parts(scope)
    env = base_env.copy()
    _apply_imports(own, env)
    _apply_aliases(own, env)
    for node in own:
        if isinstance(node, ast.Call):
            _check_call(node, env, missing)
    for child in children:
        _analyze_scope(child, env, missing)


def _wait_calls_missing_timeout(source: str) -> list[tuple[int, str]]:
    """Return ``(line, call)`` for blocking calls without a real ``timeout=``."""
    tree = ast.parse(source)
    missing: list[tuple[int, str]] = []
    _analyze_scope(tree, _default_env(), missing)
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
        timeout=30,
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


@pytest.mark.parametrize(
    ("source", "expected_kind"),
    [
        # Module aliases and from-imports.
        (
            "import requests as rq\nrq.get(url)\n",
            "requests.get(...)",
        ),
        (
            "from requests import get as rget\nrget(url)\n",
            "requests.get(...)",
        ),
        (
            "import subprocess as sp\nsp.run(cmd)\n",
            "subprocess.run(...)",
        ),
        (
            "from subprocess import run as sprun\nsprun(cmd)\n",
            "subprocess.run(...)",
        ),
        (
            "from subprocess import check_output\ncheck_output(cmd)\n",
            "subprocess.check_output(...)",
        ),
        (
            "from urllib.request import urlopen as uo\nuo(url)\n",
            "urlopen(...)",
        ),
        # getattr references.
        (
            'getattr(requests, "get")(url)\n',
            "requests.get(...)",
        ),
        (
            'getattr(subprocess, "run")(cmd)\n',
            "subprocess.run(...)",
        ),
        (
            'subprocess_get = getattr(requests, "post")\nsubprocess_get(url)\n',
            "requests.post(...)",
        ),
        (
            'import requests as rq\ngetattr(rq, "delete")(url)\n',
            "requests.delete(...)",
        ),
        # Session variables and with-targets.
        (
            "s = requests.Session()\ns.get(url)\n",
            "requests.Session().get(...)",
        ),
        (
            "import requests as rq\ns = rq.Session()\ns.post(url)\n",
            "requests.Session().post(...)",
        ),
        (
            "with httpx.Client() as client:\n    client.get(url)\n",
            "httpx.Client().get(...)",
        ),
        (
            'session_get = getattr(requests.Session(), "get")\nsession_get(url)\n',
            "requests.Session().get(...)",
        ),
        # Alias flows into hand-offs.
        (
            "import requests as rq\nasyncio.to_thread(rq.get, url)\n",
            "asyncio.to_thread(<blocking call>)",
        ),
        (
            "from subprocess import run as sprun\n"
            "loop.run_in_executor(None, sprun, cmd)\n",
            "run_in_executor(<blocking call>)",
        ),
        (
            "from asyncio import to_thread as tt\nimport requests as rq\n"
            "tt(rq.get, url)\n",
            "asyncio.to_thread(<blocking call>)",
        ),
        (
            "import requests as rq\ns = rq.Session()\nasyncio.to_thread(s.get, url)\n",
            "asyncio.to_thread(<blocking call>)",
        ),
        # Aliased timeout=None still rejected.
        (
            "import requests as rq\nrq.get(url, timeout=None)\n",
            "requests.get(...)",
        ),
    ],
)
def test_aliases_and_indirect_references_are_rejected(
    source: str, expected_kind: str
) -> None:
    kinds = [kind for _line, kind in _wait_calls_missing_timeout(source)]
    assert expected_kind in kinds, (source, kinds)


def test_aliased_and_bounded_shapes_stay_clean() -> None:
    clean = [
        "import requests as rq\nrq.get(url, timeout=5)\n",
        "from subprocess import run as sprun\nsprun(cmd, timeout=30)\n",
        "import subprocess as sp\nsp.run(cmd, timeout=30)\n",
        'getattr(requests, "get")(url, timeout=5)\n',
        "s = requests.Session()\ns.get(url, timeout=5)\n",
        "with requests.Session() as s:\n    s.get(url, timeout=5)\n",
        "client = httpx.Client(timeout=5)\nclient.get(url)\n",
        "import requests as rq\nasyncio.to_thread(rq.get, url, timeout=5)\n",
        "s = requests.Session()\nvalue = s.get\n",
        "def helper():\n    return urlopen\n",
    ]
    for source in clean:
        assert _wait_calls_missing_timeout(source) == [], source
