"""Shared gate runner for the local pre-push hook and GitHub Actions.

The same gate commands run locally and in CI. CI also runs setup, install, and
artifact upload steps that the local hook does not run. Branch protection is
what makes CI block merges. A green hook does not guarantee a green CI run.

The pre-push hook (.pre-commit-config.yaml) calls this script with
``--stage pre-push`` (all gating groups). CI jobs (.github/workflows/ci.yml)
call it with ``--only <group>`` (one group per job). Commands, arguments,
environment and scope come from this file so the two entry points do not drift.

The runner enforces a hard timeout per step and one shared wall-clock budget for
the whole run, so a hanging test or tool cannot wedge a push or a CI job. The
budget caps each remaining step at what is left instead of checking only at the
end. Timeouts kill the whole process tree, which matters on Windows where child
pytest workers survive a naive ``kill``. The network-bound and documentation
checks (pip-audit, verify-requirements, docs-drift) run only in the non-gating
nightly group. They do not block pushes or merges.

Groups
------
static    ruff check . / ruff format --check . / mypy src
security  bandit -r src/ -ll
tests     scripts import sweep / gating integration / unit + coverage (reported)
hygiene   tracked-files guard (tool/agent state, secrets, scratch dumps)
nightly   docs-drift / pip-audit / verify-requirements (non-gating; ci-extended)
extended  e2e + stability + perf (nightly, non-gating; see ci-extended.yml)

Run
---
    python scripts/maintenance/ci_parity.py --stage pre-push
    python scripts/maintenance/ci_parity.py --only static
    python scripts/maintenance/ci_parity.py --only tests
    python scripts/maintenance/ci_parity.py --list

The hygiene group is stdlib-only (no tool preflight) and also runs in the
always-on .github/workflows/hygiene.yml, which has no ``paths:`` filter: a
push touching only dotfiles/reports would otherwise skip every ci.yml job —
exactly how tracked tool state reached origin (79debc0, d5864cf, 62393c0).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent

# Whole-run hard cap. The cap exists to fail loudly instead of hanging forever,
# not to constrain normal runs.
# Per-CI-job safety comes from the per-step timeouts in _build_steps: the
# static/security groups run in parallel inside their 600s jobs (longest
# step 300s), and the sequential tests group is capped here well under the
# test job's 1800s.
TOTAL_TIMEOUT_SECONDS = 900

# Environment parity with ci.yml's `test` job. Values are copied verbatim so a
# local run cannot silently diverge from CI (e.g. .env overrides, GPU probing,
# thread-count-dependent concurrency behavior).
CI_ENV: dict[str, str] = {
    "PYTHONPATH": str(ROOT_DIR / "src"),
    "IS_CI_TEST": "true",
    "TEST_API_KEY": "sk_admin_test_token_12345",
    "CUDA_VISIBLE_DEVICES": "",
    "KMP_DUPLICATE_LIB_OK": "TRUE",
    "OMP_NUM_THREADS": "1",
    # conftest/config load .env via python-dotenv; CI has no .env file. Disable
    # it for parity runs so a developer's local .env cannot change test results.
    "DOTENV_DISABLE": "1",
}

# Keep in sync with the setup-python steps in .github/workflows/ci.yml. A
# different local interpreter can pass while the CI job fails (or the other way
# around), so the version is checked before any gate runs.
CI_PYTHON_VERSION: tuple[int, int] = (3, 11)

CI_TOOLS_FILE = ROOT_DIR / "requirements" / "ci-tools.txt"

# Name -> (console script, module fallback). The version check uses _tool() so
# it inspects the same binary the gate will run. Env-sensitive tools (mypy
# resolves project imports, pytest loads plugins) always run via
# ``sys.executable -m`` instead: a console script found on PATH can belong
# to a different environment than the ``python`` the gate steps use, and
# checking its version proved nothing about the environment actually used.
MODULE_FORM_TOOLS = frozenset({"mypy", "pytest"})
VERSION_TOOLS: dict[str, tuple[str, str]] = {
    "ruff": ("ruff", "ruff"),
    "mypy": ("mypy", "mypy"),
    "bandit": ("bandit", "bandit"),
    "pip-audit": ("pip-audit", "pip_audit"),
    "pytest": ("pytest", "pytest"),
}

# Distributions with no --version entry point whose installed version
# changes gate verdicts: pytest-cov/coverage decide the coverage gate, the
# types-* stubs decide which mypy errors exist at all, and the pytest
# plugins/pre-commit framework decide test and hook semantics. Checked against
# the ci-tools.txt pins in the sys.executable environment -- the same env
# the module-form mypy/pytest gates run in and the install hint targets.
DIST_VERSION_TOOLS: tuple[str, ...] = (
    "pytest-cov",
    "coverage",
    "types-PyYAML",
    "types-psutil",
    "types-requests",
    # Behavior-changing pytest plugins and the hook framework itself:
    # asyncio_mode=auto and the hard per-test timeout are pin semantics,
    # and pre-commit version decides pre-push range handling.
    "pytest-asyncio",
    "pytest-timeout",
    "pytest-mock",
    "pre-commit",
)

OS_ENV_ALLOWLIST = (
    "PATH",  # executable lookup on both platforms
    "PATHEXT",  # executable extensions on Windows
    "COMSPEC",  # shell used by subprocess on Windows
    "SYSTEMROOT",  # Windows DLL and CRT lookup
    "WINDIR",  # Windows system directory lookup
    "SYSTEMDRIVE",  # Windows system drive lookup
    "TEMP",  # temporary files on Windows
    "TMP",  # temporary files on Windows
    "TMPDIR",  # temporary files on POSIX
    "HOME",  # user config location on POSIX
    "USERPROFILE",  # user profile location on Windows
    "HOMEDRIVE",  # home drive on Windows
    "HOMEPATH",  # home path on Windows
    "APPDATA",  # RoamingAppData on Windows
    "LOCALAPPDATA",  # LocalAppData on Windows
    "PROGRAMDATA",  # shared program data on Windows
    "NUMBER_OF_PROCESSORS",  # default worker count on Windows
    "LANG",  # locale and encoding on POSIX
    "LC_ALL",  # locale override on POSIX
)


def _gate_env() -> dict[str, str]:
    env = {key: os.environ[key] for key in OS_ENV_ALLOWLIST if key in os.environ}
    env.update(CI_ENV)
    return env


# Gate-scope paths: a SUPERSET of ci.yml's `on.*.paths`, plus every file
# the gates read from the worktree (readme.md for the nightly docs check). Scope decides
# only the dirty-worktree guard (uncommitted gate-scope files block the
# push, since gates would otherwise pass on worktree bytes CI never sees);
# the pre-push stage always runs the gates, so no range interpretation can
# skip a push that CI would run.
TRIGGER_PREFIXES = (
    "src/",
    "tests/",
    "scripts/",
    "requirements/",
    ".github/workflows/",
)
TRIGGER_FILES = (
    "pyproject.toml",
    "config.yml",
    ".pre-commit-config.yaml",
    "readme.md",
    "requirements.txt",
    "requirements-win.txt",
    # Alternate tool-config discovery files: pytest/ruff/mypy prefer these
    # over pyproject.toml when present, and ruff respects .gitignore, so an
    # uncommitted one changes gate verdicts exactly like pyproject does.
    "pytest.ini",
    "tox.ini",
    "setup.cfg",
    "mypy.ini",
    ".mypy.ini",
    "ruff.toml",
    ".ruff.toml",
    ".gitignore",
)

# Gating integration files. Each entry is deterministic and Ollama-free; the
# runner executes them in ONE pytest process to amortize the ~5-6s heavy import
# cost per process. Failures here are real regressions, not flaky infra.
GATING_INTEGRATION_FILES: tuple[str, ...] = (
    "tests/integration/test_rag_integration.py",
    "tests/integration/test_streaming_response.py",
    "tests/security/test_cache_security.py",
    "tests/security/test_security_suite.py",
    "tests/security/test_diskcache_pickle_rce_regression.py",
    "tests/integration/test_caching_system.py",
    "tests/integration/test_api_auth_login.py",
    "tests/integration/test_api_pdf_serving.py",
    "tests/integration/test_global_exception_handler.py",
    "tests/integration/test_ownership_hardening.py",
    "tests/integration/test_pdf_library_retention.py",
    "tests/integration/test_stream_error_isolation.py",
    "tests/integration/test_api_endpoints.py",
    "tests/integration/test_chat_expander_verify_b.py",
    "tests/integration/test_thread_safety.py",
    # Promoted deterministic coverage (previously excluded from CI).
    "tests/stability/test_session_concurrency.py",
    "tests/integration/test_pipeline_build_once.py",
    "tests/integration/test_rag_state_propagation.py",
    "tests/integration/test_session_management.py",
    "tests/integration/test_auth_bootstrap.py",
    "tests/integration/test_stream_ttft.py",
    "tests/integration/test_incremental_citation_dispatch.py",
    "tests/integration/test_metadata_propagation.py",
    "tests/integration/test_pipeline_edge_cases.py",
    "tests/integration/test_streamlit_ui_lifecycle.py",
    "tests/integration/test_ui_persistence_real.py",
    "tests/integration/test_dynamic_model_loading.py",
    "tests/integration/test_input_boundaries.py",
    "tests/integration/test_defects_verification.py",
    "tests/integration/test_rag_resource_manager_retirement.py",
    # Orphaned deterministic AppTest coverage promoted to gating. These were in
    # no CI group: verify_b was gated but its Lane A sibling verify_a was not,
    # and the streaming empty-body contract test was unlisted. Both are
    # Ollama-free (IS_CI_TEST stubs) and reset SessionManager per test via
    # tests/conftest.py, so they meet the deterministic-Ollama-free bar above.
    "tests/integration/test_chat_expander_verify_a.py",
    "tests/integration/test_streaming_status_empty_body.py",
)

# Real-model integration: needs a running Ollama + pulled models. Never gating;
# only the nightly ci-extended.yml `real-ollama` job runs this group, with
# IS_CI_TEST removed so the module-level skipif guards do not fire.
REAL_MODEL_FILES: tuple[str, ...] = (
    "tests/integration/test_upload_flow.py",
    "tests/integration/test_consecutive_queries.py",
    "tests/integration/test_resource_optimization.py",
)

# Non-gating (nightly) coverage: browser e2e, long perf, resource stability.
EXTENDED_PATHS: tuple[str, ...] = (
    "tests/stability",
    "tests/e2e",
    "tests/integration/test_performance_monitor.py",
)


@dataclass(frozen=True)
class Step:
    name: str
    group: str
    argv: tuple[str, ...]
    timeout: int
    stream: bool = False
    unset_env: tuple[str, ...] = ()


@dataclass
class StepResult:
    step: Step
    returncode: int
    duration: float
    output: str
    timed_out: bool = False

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.timed_out


def _tool(binary: str, module: str) -> list[str]:
    """Prefer the console script (CI parity) but fall back to ``-m module``."""
    found = shutil.which(binary)
    if found:
        return [found]
    return [sys.executable, "-m", module]


_PIN_RE = re.compile(
    r"^\s*(?P<name>[A-Za-z0-9][A-Za-z0-9_.-]*)==(?P<version>[^\s;#]+)",
    re.IGNORECASE,
)
_VERSION_RE = re.compile(r"\b(\d+\.\d+(?:\.\d+)*)\b")


def _pinned_tool_versions() -> dict[str, str]:
    pins: dict[str, str] = {}
    for line in CI_TOOLS_FILE.read_text(encoding="utf-8").splitlines():
        match = _PIN_RE.match(line)
        if match:
            pins[match.group("name").lower()] = match.group("version")
    return pins


def _installed_tool_version(argv: list[str]) -> str:
    try:
        result = subprocess.run(
            [*argv, "--version"],
            cwd=str(ROOT_DIR),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
            timeout=15,
        )
    except (OSError, subprocess.TimeoutExpired):
        return "<unavailable>"
    if result.returncode != 0:
        return "<unavailable>"
    for stream in (result.stdout, result.stderr):
        match = _VERSION_RE.search(stream)
        if match:
            return match.group(1)
    return "<unknown>"


def _preflight_tool_versions() -> bool:
    try:
        pins = _pinned_tool_versions()
    except OSError as exc:
        print(f"[ci-parity] FAILED: cannot read {CI_TOOLS_FILE}: {exc}", flush=True)
        return False

    problems: list[str] = []
    for name, (binary, module) in VERSION_TOOLS.items():
        expected = pins.get(name)
        if expected is None:
            problems.append(f"{name}: no pin in {CI_TOOLS_FILE.name}")
            continue
        argv = (
            [sys.executable, "-m", module]
            if name in MODULE_FORM_TOOLS
            else _tool(binary, module)
        )
        actual = _installed_tool_version(argv)
        if actual != expected:
            problems.append(f"{name}: installed {actual}, expected {expected}")

    for dist in DIST_VERSION_TOOLS:
        expected = pins.get(dist.lower())
        if expected is None:
            problems.append(f"{dist}: no pin in {CI_TOOLS_FILE.name}")
            continue
        try:
            actual = metadata.version(dist)
        except metadata.PackageNotFoundError:
            actual = "<missing>"
        if actual != expected:
            problems.append(f"{dist}: installed {actual}, expected {expected}")

    if not problems:
        return True
    print("[ci-parity] FAILED: gate tool versions do not match CI pins.", flush=True)
    for problem in problems:
        print(f"[ci-parity]   {problem}", flush=True)
    install_cmd = f"python -m pip install -r {CI_TOOLS_FILE.relative_to(ROOT_DIR)}"
    print(f"[ci-parity]   Install with: {install_cmd}", flush=True)
    return False


def _preflight_python() -> bool:
    actual = sys.version_info[:2]
    expected = CI_PYTHON_VERSION
    if actual != expected:
        print(
            f"[ci-parity] FAILED: Python {actual[0]}.{actual[1]}, expected "
            f"{expected[0]}.{expected[1]} (ci.yml setup-python).",
            flush=True,
        )
        return False
    return True


def _build_steps() -> list[Step]:
    py = sys.executable
    ruff = _tool("ruff", "ruff")
    bandit = _tool("bandit", "bandit")
    pip_audit = _tool("pip-audit", "pip_audit")

    return [
        Step(
            name="ruff-check",
            group="static",
            argv=(*ruff, "check", "."),
            timeout=180,
        ),
        Step(
            name="ruff-format",
            group="static",
            argv=(*ruff, "format", "--check", "."),
            timeout=180,
        ),
        Step(
            name="mypy",
            group="static",
            # Module form (see MODULE_FORM_TOOLS) and --platform linux: the
            # CI static job analyzes on ubuntu-latest, so a local Windows
            # run must target linux too or platform-conditional type errors
            # pass locally and fail CI.
            argv=(py, "-m", "mypy", "src", "--platform", "linux"),
            timeout=300,
        ),
        Step(
            name="bandit",
            group="security",
            argv=(*bandit, "-r", "src/", "-ll"),
            timeout=180,
        ),
        Step(
            name="tracked-files",
            group="hygiene",
            argv=(py, "scripts/maintenance/check_tracked_files.py"),
            timeout=60,
        ),
        Step(
            name="import-sweep",
            group="tests",
            argv=(
                py,
                "scripts/maintenance/check_imports.py",
                "--paths",
                "scripts",
                "tests",
            ),
            timeout=180,
        ),
        Step(
            name="integration",
            group="tests",
            argv=(py, "-m", "pytest", *GATING_INTEGRATION_FILES),
            timeout=600,
            stream=True,
        ),
        Step(
            name="unit+coverage",
            group="tests",
            argv=(
                py,
                "-m",
                "pytest",
                "--cov=src",
                "--cov-report=term",
                "--cov-report=xml",
                "--disable-warnings",
                "tests/unit/",
            ),
            timeout=900,
            stream=True,
        ),
        Step(
            name="docs-drift",
            group="nightly",
            argv=(py, "scripts/maintenance/update_docs.py", "--check"),
            timeout=60,
        ),
        Step(
            name="pip-audit",
            group="nightly",
            argv=(*pip_audit, "-r", "requirements.txt", "--skip-editable"),
            timeout=240,
        ),
        Step(
            name="verify-requirements",
            group="nightly",
            argv=(py, "scripts/maintenance/verify_requirements.py"),
            timeout=300,
        ),
        Step(
            name="extended",
            group="extended",
            argv=(py, "-m", "pytest", *EXTENDED_PATHS),
            timeout=1800,
            stream=True,
        ),
        Step(
            name="real-model",
            group="real",
            argv=(py, "-m", "pytest", *REAL_MODEL_FILES),
            timeout=1800,
            stream=True,
            unset_env=("IS_CI_TEST",),
        ),
    ]


def _git(*args: str) -> str | None:
    try:
        result = subprocess.run(
            # quotePath=false: non-ASCII paths come back raw instead of
            # C-style quoted ("src/caf\303\251.py"), which the prefix
            # matching in _touches_ci_scope would miss. Decode as UTF-8
            # explicitly: locale decoding (e.g. cp949 on Korean Windows)
            # would mangle the raw bytes git emits.
            ["git", "-c", "core.quotePath=false", *args],
            cwd=str(ROOT_DIR),
            capture_output=True,
            check=True,
            timeout=30,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.decode("utf-8", errors="replace")


def _touches_ci_scope(files: list[str]) -> bool:
    for path in files:
        normalized = path.replace("\\", "/")
        if normalized in TRIGGER_FILES:
            return True
        if normalized.startswith(TRIGGER_PREFIXES):
            return True
    return False


def _is_cache_noise(path: str) -> bool:
    """Bytecode/cache artifacts under gate trees never steer a gate."""
    parts = path.replace("\\", "/").split("/")
    noise_dirs = {"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"}
    if any(part in noise_dirs or part.endswith(".egg-info") for part in parts):
        return True
    return path.endswith((".pyc", ".pyo"))


def _local_changes() -> list[str]:
    git_queries = (
        ("diff", "--name-only"),
        ("diff", "--cached", "--name-only"),
        ("ls-files", "--others", "--exclude-standard"),
    )
    files: set[str] = set()
    for args in git_queries:
        output = _git(*args)
        if output:
            files.update(line for line in output.splitlines() if line.strip())
    # Ignored .py files in gate-run trees still steer local gates (pytest
    # collects them, mypy/coverage analyze src/) while CI never sees
    # them. Scoped to the directories ci_parity actually runs; other
    # ignored artifacts (eval outputs, caches) are not gate inputs.
    ignored_output = _git(
        "ls-files",
        "--others",
        "--ignored",
        "--exclude-standard",
        "--",
        "src",
        "tests/unit",
        "tests/integration",
        "tests/security",
        "tests/stability",
        "tests/e2e",
        "tests/conftest.py",
    )
    if ignored_output:
        files.update(
            line
            for line in ignored_output.splitlines()
            if line.strip() and line.endswith(".py") and not _is_cache_noise(line)
        )
    return sorted(files)


def _blocking_local_changes() -> list[str]:
    return sorted(path for path in _local_changes() if _touches_ci_scope([path]))


def _abort_on_local_changes() -> bool:
    blocking = _blocking_local_changes()
    if not blocking:
        return False
    print(
        "[ci-parity] FAILED: pre-push runs against committed files. "
        "Commit or stash these gate-scope paths:",
        flush=True,
    )
    for path in blocking:
        print(f"[ci-parity]   {path}", flush=True)
    print(
        "[ci-parity]   Use --force-all to run gates against this worktree.", flush=True
    )
    return True


def _abort_on_wrong_tree() -> bool:
    """Abort when the push target tree is not the checked-out HEAD.

    Gates run on the worktree (see _run_step cwd=ROOT_DIR), so pushing a
    refspec whose tip is not HEAD would validate the wrong tree and push
    the unvalidated one. pre-commit exposes one range via
    PRE_COMMIT_TO_REF; when it names a commit other than HEAD, refuse.
    Multi-ref pushes are handled by the tracked .githooks/pre-push stdin
    guard; this covers framework-only installs for the selected ref.
    """
    to_ref = os.environ.get("PRE_COMMIT_TO_REF")
    if not to_ref or set(to_ref) == {"0"}:
        return False
    peeled = _git("rev-parse", "--verify", f"{to_ref}^{{commit}}")
    head = _git("rev-parse", "HEAD")
    if peeled is None or head is None:
        print(
            "[ci-parity] FAILED: cannot resolve push target or HEAD; "
            "refusing to gate an unknown tree.",
            flush=True,
        )
        return True
    if peeled.strip() != head.strip():
        print(
            "[ci-parity] FAILED: gates run on the checked-out tree, but "
            f"this push targets {peeled.strip()[:12]} while HEAD is "
            f"{head.strip()[:12]}. Check out the branch being pushed "
            "(or push from its worktree), then retry.",
            flush=True,
        )
        return True
    return False


def _kill_tree(proc: subprocess.Popen[bytes]) -> None:
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
            capture_output=True,
            check=False,
            timeout=30,
        )
    else:  # pragma: no cover - POSIX fallback
        proc.kill()


def _run_step(step: Step, deadline: float | None = None) -> StepResult:
    env = _gate_env()
    for key in step.unset_env:
        env.pop(key, None)
    started = time.perf_counter()
    print(f"[ci-parity] >>> {step.name}: {' '.join(step.argv)}", flush=True)

    budget = step.timeout
    if deadline is not None:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return StepResult(
                step,
                -1,
                0.0,
                "[ci-parity] wall-clock budget exhausted before step started",
                True,
            )
        budget = min(budget, remaining)

    if step.stream:
        proc = subprocess.Popen(
            list(step.argv),
            cwd=str(ROOT_DIR),
            env=env,
            stdout=None,
            stderr=subprocess.STDOUT,
        )
        timed_out = False
        try:
            proc.wait(timeout=budget)
        except subprocess.TimeoutExpired:
            timed_out = True
            _kill_tree(proc)
            # Defensive: process may already be gone after _kill_tree.
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=30)
        duration = time.perf_counter() - started
        return StepResult(
            step,
            proc.returncode if proc.returncode is not None else -1,
            duration,
            "",
            timed_out,
        )

    proc = subprocess.Popen(
        list(step.argv),
        cwd=str(ROOT_DIR),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    timed_out = False
    try:
        raw, _ = proc.communicate(timeout=budget)
    except subprocess.TimeoutExpired:
        timed_out = True
        _kill_tree(proc)
        try:
            raw, _ = proc.communicate(timeout=30)
        except subprocess.TimeoutExpired:  # pragma: no cover - defensive
            raw = b""
    duration = time.perf_counter() - started
    output = (raw or b"").decode("utf-8", errors="replace")
    return StepResult(
        step,
        proc.returncode if proc.returncode is not None else -1,
        duration,
        output,
        timed_out,
    )


def _tail(text: str, limit: int = 80) -> str:
    lines = text.splitlines()
    return "\n".join(lines[-limit:])


def _report(result: StepResult) -> None:
    status = "TIMEOUT" if result.timed_out else ("PASS" if result.ok else "FAIL")
    print(
        f"[ci-parity] {status:<7} {result.step.name:<16} {result.duration:6.1f}s",
        flush=True,
    )
    if not result.ok and result.output:
        print(f"----- {result.step.name} output (tail) -----", flush=True)
        print(_tail(result.output), flush=True)
        print(f"----- end {result.step.name} -----", flush=True)


def _run_group(
    steps: list[Step], parallel: bool, deadline: float | None = None
) -> bool:
    if not steps:
        return True
    results: list[StepResult] = []
    if deadline is not None and time.monotonic() >= deadline:
        results = [
            StepResult(
                step,
                -1,
                0.0,
                "[ci-parity] wall-clock budget exhausted before group started",
                True,
            )
            for step in steps
        ]
    elif parallel:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(steps)) as pool:
            futures = {pool.submit(_run_step, step, deadline): step for step in steps}
            for future in concurrent.futures.as_completed(futures):
                results.append(future.result())
        order = {step.name: i for i, step in enumerate(steps)}
        results.sort(key=lambda r: order[r.step.name])
    else:
        results = [_run_step(step, deadline) for step in steps]
    for result in results:
        _report(result)
    return all(result.ok for result in results)


def _select_steps(steps: list[Step], groups: list[str]) -> list[Step]:
    return [step for step in steps if step.group in groups]


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=["pre-push"],
        help="Run all gating groups (pre-push hook).",
    )
    parser.add_argument(
        "--only",
        choices=[
            "static",
            "security",
            "tests",
            "hygiene",
            "nightly",
            "extended",
            "real",
        ],
        help="Run a single group (CI jobs).",
    )
    parser.add_argument(
        "--force-all",
        action="store_true",
        help="Ignore changed-file scoping and always run.",
    )
    parser.add_argument("--list", action="store_true", help="List steps and exit.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    steps = _build_steps()

    if args.list:
        for step in steps:
            print(f"{step.group:<9} {step.name:<16} timeout={step.timeout}s")
        return 0

    if args.stage == "pre-push" and not args.force_all:
        if _abort_on_wrong_tree() or _abort_on_local_changes():
            return 1

    gating = args.stage == "pre-push" or args.only in {
        "static",
        "security",
        "tests",
        "nightly",
    }
    if gating and (not _preflight_python() or not _preflight_tool_versions()):
        return 1

    deadline = time.monotonic() + TOTAL_TIMEOUT_SECONDS
    if args.only:
        selected = _select_steps(steps, [args.only])
        if args.only in {"extended", "real"}:
            return 0 if _run_group(selected, parallel=False) else 1
        parallel = args.only in {"static", "security", "nightly"}
        return 0 if _run_group(selected, parallel=parallel, deadline=deadline) else 1

    # Pre-push stage always runs the gates. The former changed-file skip
    # trusted a single two-dot push range, but CI trigger semantics differ
    # per event: pre-commit exposes only the first refspec of a multi-ref
    # push, and pull_request triggers on the three-dot merge-base diff.
    # Any of those could carry gate-scope changes past a green hook, so
    # the skip is deleted rather than patched range by range.
    started = time.perf_counter()

    static_security = _select_steps(steps, ["static", "security", "hygiene"])
    tests = _select_steps(steps, ["tests"])

    if not _run_group(static_security, parallel=True, deadline=deadline):
        print("[ci-parity] Static/security gates FAILED.", flush=True)
        return 1
    if not _run_group(tests, parallel=False, deadline=deadline):
        print("[ci-parity] Test gates FAILED.", flush=True)
        return 1

    elapsed = time.perf_counter() - started

    print(
        f"[ci-parity] All gating checks PASSED in {elapsed:.1f}s "
        f"(budget {TOTAL_TIMEOUT_SECONDS}s).",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
