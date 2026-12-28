"""Drift guards for the CI <-> pre-push parity contract.

The whole "pre-push green => CI green" claim rests on both entry points running
the SAME commands. These tests fail if someone re-inlines a gating command into
ci.yml, adds a second pre-push hook, reintroduces a blocking coverage floor,
moves a nightly check into a gating group, or deletes a gating test file from
the single source of truth.
"""

from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
import time
from pathlib import Path
from types import ModuleType

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
CI_PY = ROOT / "scripts" / "maintenance" / "ci_parity.py"


def _load_ci_parity() -> ModuleType:
    spec = importlib.util.spec_from_file_location("ci_parity", CI_PY)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["ci_parity"] = module
    spec.loader.exec_module(module)
    return module


ci_parity = _load_ci_parity()


def _load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _run_blocks(workflow: dict) -> list[str]:
    blocks: list[str] = []
    for job in workflow["jobs"].values():
        for step in job.get("steps", []):
            run = step.get("run")
            if isinstance(run, str):
                blocks.append(run)
    return blocks


def test_coverage_is_reported_not_gated() -> None:
    """Coverage stays visible in the unit step output, but no coverage floor
    blocks the gate: the step must not carry --cov-fail-under."""
    steps = ci_parity._build_steps()
    unit_steps = [s for s in steps if s.name == "unit+coverage"]
    assert len(unit_steps) == 1
    argv = unit_steps[0].argv
    assert "--cov=src" in argv
    assert not any(arg.startswith("--cov-fail-under") for arg in argv)


def test_gating_files_exist() -> None:
    missing = [
        p for p in ci_parity.GATING_INTEGRATION_FILES if not (ROOT / p).is_file()
    ]
    assert not missing, f"gating files missing: {missing}"
    missing_real = [p for p in ci_parity.REAL_MODEL_FILES if not (ROOT / p).is_file()]
    assert not missing_real, f"real-model files missing: {missing_real}"


def test_gating_list_has_no_duplicates() -> None:
    files = ci_parity.GATING_INTEGRATION_FILES
    assert len(files) == len(set(files))


def test_ci_yml_delegates_every_gating_group() -> None:
    workflow = _load_yaml(ROOT / ".github" / "workflows" / "ci.yml")
    runs = "\n".join(_run_blocks(workflow))
    for group in ("static", "security", "tests"):
        assert re.search(rf"ci_parity\.py\s+--only\s+{group}\b", runs), (
            f"ci.yml does not delegate the '{group}' group to ci_parity.py"
        )


_RAW_GATE = re.compile(
    r"^\s*(?:python\s+-m\s+)?(?:pytest|ruff|mypy|bandit|pip-audit)\b"
)


def test_ci_yml_has_no_inline_gating_commands() -> None:
    workflow = _load_yaml(ROOT / ".github" / "workflows" / "ci.yml")
    offenders: list[str] = []
    for block in _run_blocks(workflow):
        for line in block.splitlines():
            if _RAW_GATE.match(line):
                offenders.append(line.strip())
    assert not offenders, (
        "ci.yml inlines gating commands; move them into ci_parity.py so the "
        f"pre-push hook cannot drift: {offenders}"
    )


def test_pre_push_has_only_the_parity_hooks() -> None:
    config = _load_yaml(ROOT / ".pre-commit-config.yaml")
    ids: list[str] = []
    for repo in config["repos"]:
        for hook in repo["hooks"]:
            stages = hook.get("stages") or []
            if "pre-push" in stages:
                ids.append(hook["id"])
    assert sorted(ids) == ["ci-parity"], (
        f"pre-push must run exactly the ci-parity gate; found: {ids}"
    )


def test_pre_push_ci_parity_uses_the_pre_push_stage() -> None:
    config = _load_yaml(ROOT / ".pre-commit-config.yaml")
    entries = [
        hook["entry"]
        for repo in config["repos"]
        for hook in repo["hooks"]
        if hook["id"] == "ci-parity"
    ]
    assert len(entries) == 1
    assert "--stage pre-push" in entries[0]


def test_verify_requirements_runs_as_nightly_step() -> None:
    """Requirements resolvability is a nightly check, not a push gate: CI
    installs already prove resolvability on every gating run, and pinning
    this on every push charged ~37s to pushes that never touched a
    requirements file."""
    steps = ci_parity._build_steps()
    matches = [s for s in steps if s.name == "verify-requirements"]
    assert len(matches) == 1
    assert matches[0].group == "nightly"
    assert "scripts/maintenance/verify_requirements.py" in matches[0].argv


def test_docs_drift_step_uses_unified_docs_sync() -> None:
    """The nightly docs-drift check runs the unified docs sync (readme.md +
    scripts/README.md + docs/README.md), not the readme-only tool."""
    steps = ci_parity._build_steps()
    matches = [s for s in steps if s.name == "docs-drift"]
    assert len(matches) == 1
    assert matches[0].group == "nightly"
    assert "scripts/maintenance/update_docs.py" in matches[0].argv


def test_demoted_checks_stay_out_of_gating_groups() -> None:
    """pip-audit (network/CVE churn), docs-drift (README cosmetics), and
    verify-requirements run nightly only. A push must not block on checks
    that change independently of the pushed code."""
    steps = ci_parity._build_steps()
    demoted = {"pip-audit", "verify-requirements", "docs-drift"}
    nightly = {s.name for s in steps if s.group == "nightly"}
    gating = {s.name for s in steps if s.group in {"static", "security", "tests"}}
    assert demoted <= nightly
    assert not demoted & gating


def test_mypy_uses_sqlite_cache() -> None:
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert re.search(r"^sqlite_cache\s*=\s*true", text, re.MULTILINE)


def test_pytest_has_hard_timeout() -> None:
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert re.search(r"^timeout\s*=\s*\d+", text, re.MULTILINE)


def test_changed_file_scoping_matches_ci_trigger_paths() -> None:
    workflow = _load_yaml(ROOT / ".github" / "workflows" / "ci.yml")
    # PyYAML resolves the bare `on:` key to boolean True.
    triggers = workflow.get("on") or workflow.get(True)
    assert isinstance(triggers, dict), "ci.yml has no on: trigger block"
    ci_paths: set[str] = set()
    for event in triggers.values():
        if isinstance(event, dict):
            ci_paths.update(event.get("paths", []))

    prefixes = {p.rstrip("*").rstrip("/") + "/" for p in ci_paths if p.endswith("/**")}
    missing = prefixes - set(ci_parity.TRIGGER_PREFIXES)
    assert not missing, (
        "ci_parity would skip a push that CI runs: missing trigger prefixes "
        f"{sorted(missing)}"
    )


def test_pre_push_blocks_dirty_gate_files(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    src = repo / "src"
    src.mkdir(parents=True)
    tracked = src / "tracked.py"
    tracked.write_text("VALUE = 1\n", encoding="utf-8")

    def git(*args: str) -> None:
        subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)

    git("init", "-q")
    git("config", "user.email", "test@example.com")
    git("config", "user.name", "Test")
    git("add", "src/tracked.py")
    git("commit", "-q", "-m", "initial")
    tracked.write_text("VALUE = 2\n", encoding="utf-8")

    copied_script = repo / "scripts" / "maintenance" / "ci_parity.py"
    copied_script.parent.mkdir(parents=True)
    copied_script.write_text(CI_PY.read_text(encoding="utf-8"), encoding="utf-8")

    result = subprocess.run(
        [sys.executable, str(copied_script), "--stage", "pre-push"],
        cwd=repo,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    output = result.stdout + result.stderr

    assert result.returncode == 1
    assert "src/tracked.py" in output


def test_pre_push_blocks_dirty_non_ascii_gate_files(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    src = repo / "src"
    src.mkdir(parents=True)
    tracked = src / "café.py"
    tracked.write_text("VALUE = 1\n", encoding="utf-8")

    def git(*args: str) -> None:
        subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)

    # Commit the copied script too: left untracked it would itself trip the
    # dirty guard (scripts/ is gate scope) and mask the café.py path check.
    copied_script = repo / "scripts" / "maintenance" / "ci_parity.py"
    copied_script.parent.mkdir(parents=True)
    copied_script.write_text(CI_PY.read_text(encoding="utf-8"), encoding="utf-8")

    git("init", "-q")
    git("config", "user.email", "test@example.com")
    git("config", "user.name", "Test")
    git("add", ".")
    git("commit", "-q", "-m", "initial")
    tracked.write_text("VALUE = 2\n", encoding="utf-8")

    result = subprocess.run(
        [sys.executable, str(copied_script), "--stage", "pre-push"],
        cwd=repo,
        capture_output=True,
        check=False,
    )
    output = (result.stdout + result.stderr).decode("utf-8", errors="replace")

    assert result.returncode == 1
    assert "Commit or stash these gate-scope paths" in output


def test_pre_push_blocks_dirty_readme(tmp_path: Path) -> None:
    """readme.md is gate scope, so an uncommitted readme must block the
    push: gates read files from the worktree, and a dirty readme would let
    local passes stand on bytes CI never sees."""
    repo = tmp_path / "repo"
    repo.mkdir(parents=True)
    readme = repo / "readme.md"
    readme.write_text("v0\n", encoding="utf-8")

    def git(*args: str) -> None:
        subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)

    copied_script = repo / "scripts" / "maintenance" / "ci_parity.py"
    copied_script.parent.mkdir(parents=True)
    copied_script.write_text(CI_PY.read_text(encoding="utf-8"), encoding="utf-8")

    git("init", "-q")
    git("config", "user.email", "test@example.com")
    git("config", "user.name", "Test")
    git("add", ".")
    git("commit", "-q", "-m", "initial")
    readme.write_text("v1 uncommitted\n", encoding="utf-8")

    result = subprocess.run(
        [sys.executable, str(copied_script), "--stage", "pre-push"],
        cwd=repo,
        capture_output=True,
        check=False,
    )
    output = (result.stdout + result.stderr).decode("utf-8", errors="replace")

    assert result.returncode == 1
    assert "readme.md" in output
    assert "Commit or stash these gate-scope paths" in output


@pytest.mark.parametrize(
    "config_name", ["pytest.ini", "mypy.ini", ".ruff.toml", ".gitignore"]
)
def test_pre_push_blocks_dirty_tool_config_files(
    tmp_path: Path, config_name: str
) -> None:
    """Tool config discovery prefers pytest.ini/mypy.ini/.ruff.toml over
    pyproject.toml and ruff respects .gitignore: an uncommitted one must
    block the push just like a dirty pyproject.toml."""
    repo = tmp_path / "repo"
    repo.mkdir(parents=True)
    config_file = repo / config_name
    config_file.write_text("initial\n", encoding="utf-8")

    def git(*args: str) -> None:
        subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)

    copied_script = repo / "scripts" / "maintenance" / "ci_parity.py"
    copied_script.parent.mkdir(parents=True)
    copied_script.write_text(CI_PY.read_text(encoding="utf-8"), encoding="utf-8")

    git("init", "-q")
    git("config", "user.email", "test@example.com")
    git("config", "user.name", "Test")
    git("add", ".")
    git("commit", "-q", "-m", "initial")
    config_file.write_text("changed\n", encoding="utf-8")

    result = subprocess.run(
        [sys.executable, str(copied_script), "--stage", "pre-push"],
        cwd=repo,
        capture_output=True,
        check=False,
    )
    output = (result.stdout + result.stderr).decode("utf-8", errors="replace")

    assert result.returncode == 1
    assert config_name in output


def test_pre_push_blocks_ignored_gate_tree_files(tmp_path: Path) -> None:
    """A gitignored file under tests/unit/ is collected by local pytest but
    absent in CI; the dirty guard must still block on it."""
    repo = tmp_path / "repo"
    tests_dir = repo / "tests" / "unit"
    tests_dir.mkdir(parents=True)
    (repo / ".gitignore").write_text(
        "tests/unit/ignored_probe_test.py\n", encoding="utf-8"
    )
    (tests_dir / "test_ok.py").write_text("def test_ok(): pass\n", encoding="utf-8")
    (tests_dir / "ignored_probe_test.py").write_text(
        "def test_probe(): pass\n", encoding="utf-8"
    )

    def git(*args: str) -> None:
        subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)

    copied_script = repo / "scripts" / "maintenance" / "ci_parity.py"
    copied_script.parent.mkdir(parents=True)
    copied_script.write_text(CI_PY.read_text(encoding="utf-8"), encoding="utf-8")

    git("init", "-q")
    git("config", "user.email", "test@example.com")
    git("config", "user.name", "Test")
    git("add", ".")
    git("commit", "-q", "-m", "initial")

    result = subprocess.run(
        [sys.executable, str(copied_script), "--stage", "pre-push"],
        cwd=repo,
        capture_output=True,
        check=False,
    )
    output = (result.stdout + result.stderr).decode("utf-8", errors="replace")

    assert result.returncode == 1
    assert "ignored_probe_test.py" in output


def test_pre_push_aborts_when_push_target_is_not_head(tmp_path: Path) -> None:
    """Gates execute on the checked-out tree; pushing another ref from
    this checkout must abort instead of validating the wrong tree."""
    import os

    repo = tmp_path / "repo"
    repo.mkdir(parents=True)
    (repo / "a.txt").write_text("a\n", encoding="utf-8")

    def git(*args: str) -> str:
        result = subprocess.run(
            ["git", *args],
            cwd=repo,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        return result.stdout.strip()

    copied_script = repo / "scripts" / "maintenance" / "ci_parity.py"
    copied_script.parent.mkdir(parents=True)
    copied_script.write_text(CI_PY.read_text(encoding="utf-8"), encoding="utf-8")

    git("init", "-q", "-b", "main")
    git("config", "user.email", "test@example.com")
    git("config", "user.name", "Test")
    git("add", ".")
    git("commit", "-q", "-m", "initial")
    git("checkout", "-q", "-b", "other")
    (repo / "b.txt").write_text("b\n", encoding="utf-8")
    git("add", ".")
    git("commit", "-q", "-m", "other change")
    other_tip = git("rev-parse", "HEAD")
    git("checkout", "-q", "main")

    env = dict(os.environ)
    env["PRE_COMMIT_TO_REF"] = other_tip
    result = subprocess.run(
        [sys.executable, str(copied_script), "--stage", "pre-push"],
        cwd=repo,
        env=env,
        capture_output=True,
        check=False,
    )
    output = (result.stdout + result.stderr).decode("utf-8", errors="replace")

    assert result.returncode == 1
    assert "checked-out tree" in output


def test_pre_push_never_skips_gates_on_docs_only_range(tmp_path: Path) -> None:
    """A docs-only push range must still attempt the gates.

    The old skip trusted the single two-dot range pre-commit hands over:
    multi-ref pushes expose only the first ref's range, and pull_request
    CI triggers on the three-dot merge-base diff, so a src change could
    ride along ungated. Pre-push now always runs the gates; in this
    synthetic repo the gate steps themselves fail (no src/, no
    requirements.txt), which is exactly the observable difference from
    the old exit-0 skip.
    """
    import os

    repo = tmp_path / "repo"
    (repo / "scripts" / "maintenance").mkdir(parents=True)
    (repo / "requirements").mkdir(parents=True)
    copied_script = repo / "scripts" / "maintenance" / "ci_parity.py"
    copied_script.write_text(CI_PY.read_text(encoding="utf-8"), encoding="utf-8")
    (repo / "requirements" / "ci-tools.txt").write_text(
        (ROOT / "requirements" / "ci-tools.txt").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (repo / "README.md").write_text("v0\n", encoding="utf-8")

    def git(*args: str) -> str:
        result = subprocess.run(
            ["git", *args],
            cwd=repo,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        return result.stdout.strip()

    git("init", "-q")
    git("config", "user.email", "test@example.com")
    git("config", "user.name", "Test")
    git("add", ".")
    git("commit", "-q", "-m", "initial")
    base = git("rev-parse", "HEAD")
    (repo / "README.md").write_text("v1 docs only\n", encoding="utf-8")
    git("add", ".")
    git("commit", "-q", "-m", "docs only")
    head = git("rev-parse", "HEAD")

    env = dict(os.environ)
    env["PRE_COMMIT_FROM_REF"] = base
    env["PRE_COMMIT_TO_REF"] = head
    env["IS_CI_TEST"] = "true"
    env["DOTENV_DISABLE"] = "1"
    result = subprocess.run(
        [sys.executable, str(copied_script), "--stage", "pre-push"],
        cwd=repo,
        env=env,
        capture_output=True,
        check=False,
        timeout=180,
    )
    output = (result.stdout + result.stderr).decode("utf-8", errors="replace")

    assert "skipping gating checks" not in output
    assert "[ci-parity] >>>" in output


def test_ci_path_filters_include_gating_files() -> None:
    workflow = _load_yaml(ROOT / ".github" / "workflows" / "ci.yml")
    # PyYAML resolves the bare `on:` key to boolean True.
    triggers = workflow.get("on") or workflow.get(True)
    assert isinstance(triggers, dict), "ci.yml has no on: trigger block"
    required = (
        "requirements.txt",
        "requirements-win.txt",
        ".github/workflows/ci.yml",
    )
    for event in ("push", "pull_request"):
        event_config = triggers.get(event)
        assert isinstance(event_config, dict), f"ci.yml has no {event} block"
        paths = event_config.get("paths")
        assert isinstance(paths, list), f"ci.yml {event} has no paths list"
        missing = [path for path in required if path not in paths]
        assert not missing, f"{event} paths missing: {missing}"


def test_dist_preflight_covers_env_sensitive_dists() -> None:
    pins = ci_parity._pinned_tool_versions()
    missing = [
        dist for dist in ci_parity.DIST_VERSION_TOOLS if dist.lower() not in pins
    ]
    assert not missing, f"DIST_VERSION_TOOLS without ci-tools pin: {missing}"
    # The stub set is the point: each must be checked so a missing local
    # stub fails preflight loudly instead of passing mypy on Any.
    assert {"types-pyyaml", "types-psutil", "types-requests"} <= {
        dist.lower() for dist in ci_parity.DIST_VERSION_TOOLS
    }
    assert {
        "pytest-asyncio",
        "pytest-timeout",
        "pytest-mock",
        "pre-commit",
    } <= {dist.lower() for dist in ci_parity.DIST_VERSION_TOOLS}


def test_mypy_step_targets_ci_platform_via_module_form() -> None:
    steps = ci_parity._build_steps()
    mypy_steps = [s for s in steps if s.name == "mypy"]
    assert len(mypy_steps) == 1
    argv = mypy_steps[0].argv
    assert argv[1:3] == ("-m", "mypy")
    assert "--platform" in argv
    assert argv[argv.index("--platform") + 1] == "linux"


@pytest.mark.parametrize(
    "step_group", ["static", "security", "tests", "nightly", "extended", "real"]
)
def test_every_group_resolves_to_steps(step_group: str) -> None:
    steps = ci_parity._build_steps()
    assert [s for s in steps if s.group == step_group]


def test_lint_job_uses_default_checkout() -> None:
    """No docs-drift section derives from git history anymore, so the lint
    job needs no special checkout ref or fetch depth: the default
    (merge-result on pull_request) tree is what gets analyzed."""
    workflow = _load_yaml(ROOT / ".github" / "workflows" / "ci.yml")
    steps = workflow["jobs"]["lint-and-static-analysis"]["steps"]
    checkout = [
        s for s in steps if str(s.get("uses", "")).startswith("actions/checkout")
    ]
    assert len(checkout) == 1
    with_block = checkout[0].get("with") or {}
    assert "ref" not in with_block
    assert "fetch-depth" not in with_block


def test_ci_python_version_matches_workflow() -> None:
    workflow = _load_yaml(ROOT / ".github" / "workflows" / "ci.yml")
    versions: set[str] = set()
    for job in workflow["jobs"].values():
        for step in job.get("steps", []):
            if "setup-python" not in str(step.get("uses", "")):
                continue
            value = step.get("with", {}).get("python-version")
            if isinstance(value, str):
                versions.add(value)
    assert versions == {"3.11"}
    assert ".".join(str(n) for n in ci_parity.CI_PYTHON_VERSION) in versions


def test_installed_tool_version_times_out_on_hung_tool() -> None:
    started = time.monotonic()
    version = ci_parity._installed_tool_version(
        [sys.executable, "-c", "import time; time.sleep(30)"]
    )
    elapsed = time.monotonic() - started

    assert version == "<unavailable>"
    assert elapsed < 25, f"version probe was not bounded: {elapsed:.1f}s"


def test_wall_clock_budget_kills_a_hung_step() -> None:
    step = ci_parity.Step(
        name="hung",
        group="tests",
        argv=(sys.executable, "-c", "import time; time.sleep(30)"),
        timeout=30,
    )
    started = time.monotonic()
    ok = ci_parity._run_group([step], parallel=False, deadline=started + 0.5)
    elapsed = time.monotonic() - started

    assert not ok
    assert elapsed < 5, f"budget was not enforced: {elapsed:.1f}s"


def test_wall_clock_budget_skips_an_expired_group() -> None:
    step = ci_parity.Step(
        name="skipped",
        group="tests",
        argv=(sys.executable, "-c", "raise SystemExit(0)"),
        timeout=30,
    )

    assert not ci_parity._run_group(
        [step], parallel=False, deadline=time.monotonic() - 1
    )
