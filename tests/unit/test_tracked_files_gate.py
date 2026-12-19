"""Never track tool/agent state, secrets, or scratch dumps in git.

Three cleanup commits chased the same class: ``79debc0`` (``.superpowers/``,
``brainstorm/``, ``.ulw_notepad*``, report txt/png/pid/py dumps), ``d5864cf``
(``.agents/``, ``.plan_split_expander.md``) and ``62393c0``
(``.opencode/lsp.json``, re-included through a ``!`` .gitignore negation).
The last two reached origin on ``--no-verify`` pushes, and ``ci.yml``'s
paths filter means a dotfile-only push runs no CI job at all.

``scripts/maintenance/check_tracked_files.py`` is the single source of truth
for never-track paths. It runs as ci_parity group ``hygiene`` in the pre-push
hook AND in the always-on ``.github/workflows/hygiene.yml`` (no paths
filter), so even a hook-bypassed push is gated in CI. This module pins the
checker against the real past mistakes and pins the wiring.
"""

from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
CHECKER = ROOT / "scripts" / "maintenance" / "check_tracked_files.py"
CI_PARITY = ROOT / "scripts" / "maintenance" / "ci_parity.py"
HYGIENE_WF = ROOT / ".github" / "workflows" / "hygiene.yml"


def _load_module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None, f"cannot load {path}"
    assert spec.loader is not None, f"no loader for {path}"
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


checker = _load_module("check_tracked_files", CHECKER)
ci_parity = _load_module("ci_parity_for_tracked_files_gate", CI_PARITY)

# Real tracked paths removed by the three cleanup commits — every one of
# them (git show --name-status <rev>), so the AGENTS.md claim "re-flags
# every path from the three cleanups" is literally true and no single
# cleaned path can ever be un-denied by a pattern narrowing.
PAST_MISTAKES: list[str] = [
    # 62393c0: stop tracking .opencode/lsp.json
    ".opencode/lsp.json",
    # d5864cf: remove accidentally tracked dotfiles from index
    ".agents/rules/graphify.md",
    ".agents/workflows/graphify.md",
    ".plan_split_expander.md",
    # 79debc0: stop tracking agent scratch and report dumps (52 paths)
    ".superpowers/brainstorm/1089-1778513180/content/current-state.html",
    ".superpowers/brainstorm/1089-1778513180/content/initial-options-v2.html",
    ".superpowers/brainstorm/1089-1778513180/content/left-column-options.html",
    ".superpowers/brainstorm/1089-1778513180/state/server-info",
    ".superpowers/brainstorm/1089-1778513180/state/server.pid",
    ".superpowers/brainstorm/1589-1778488314/content/initial-options-v2.html",
    ".superpowers/brainstorm/1589-1778488314/content/initial-options.html",
    ".superpowers/brainstorm/1589-1778488314/state/server-info",
    ".superpowers/brainstorm/1589-1778488314/state/server.pid",
    ".superpowers/brainstorm/session-1/content/advanced-settings-plan.html",
    ".superpowers/brainstorm/session-1/content/critique-result.html",
    ".superpowers/brainstorm/session-1/content/current-logo.html",
    ".superpowers/brainstorm/session-1/content/initial-screens.html",
    ".superpowers/brainstorm/session-1/content/logo-gallery.html",
    ".superpowers/brainstorm/session-1/content/logo-options.html",
    ".superpowers/brainstorm/session-1/content/ollama-layout.html",
    ".superpowers/brainstorm/session-1/content/one-line-layout.html",
    ".superpowers/brainstorm/session-1/content/system-status-plan.html",
    ".superpowers/brainstorm/session-1/content/viewer-options.html",
    ".superpowers/brainstorm/session-1/state/server-stopped",
    ".superpowers/brainstorm/sidebar-fix/content/invisible-cause.html",
    ".superpowers/brainstorm/sidebar-fix/content/problem-analysis.html",
    ".superpowers/brainstorm/sidebar-fix/state/events",
    ".superpowers/brainstorm/sidebar-fix/state/server-stopped",
    ".ulw_notepad.md",
    ".ulw_notepad_path",
    "brainstorm/content/alternative_evaluation.html",
    "brainstorm/content/layout_analysis.html",
    "reports/f3_app_err.txt",
    "reports/f3_app_out.txt",
    "reports/highlight_scenario_1_ondemand.png",
    "reports/highlight_scenario_1_ondemand_cleaned.png",
    "reports/highlight_scenario_2_metadata_sequence_success.png",
    "reports/highlight_verification.png",
    "reports/t10_serde_test.txt",
    "reports/t11_filter_proof.txt",
    "reports/t2_warmup_proof.txt",
    "reports/t4_app_err.txt",
    "reports/t4_app_log.txt",
    "reports/t4_run_err.txt",
    "reports/t4_run_out.txt",
    "reports/t4_streamlit_pid.txt",
    "reports/t5_bench_run.txt",
    "reports/t7_sthtml_probe.txt",
    "reports/t7_sthtml_proof.txt",
    "reports/t8_app_err.txt",
    "reports/t8_app_log.txt",
    "reports/t8_probe.py",
    "reports/t8_streamlit.pid",
    "reports/t8_verify_result.txt",
    "reports/t9_serde_probe.txt",
    "reports/test_highlight_result.png",
]

# Additional shapes in the same class that must never be trackable either.
SYNTHETIC_MISTAKES: list[str] = [
    ".env",
    ".cache_hmac_key",
    "server.pem",
    "config.yml.bak-20260927",
    "debug_test.py",
    "fix_config.py",
    "find_chat_selectors.py",
    "reproduce_issue.py",
    "checklist.md",
    "context-notes.md",
    "coverage.xml",
    "cov_table.txt",
    "ci_run.log",
    "streamlit_out.txt",
    "dom_dump.html",
    "model.onnx",
    "logs/app.log",
    "src/__pycache__/core.cpython-311.pyc",
    "reports/stash_backups/fix.patch",
    "reports/query_bench_20261201_010101.json",
    # Bypass shapes proven against the first checker round: subdirectory
    # secrets, case-variant families (git index paths keep the recorded
    # case), suffix-less .bak, and nested tool state.
    "src/.env",
    ".ENV",
    ".env.production",
    "src/.env.production",
    "src/.cache_hmac_key",
    ".OpenCode/lsp.json",
    "src/.opencode/lsp.json",
    "config.yml.bak",
    "DATA/cache.db",
    ".Agents/rules/graphify.md",
    "Brainstorm/x.html",
    "src/__PYCACHE__/core.cpython-311.pyc",
    "src/.ulw_notepad.md",
]


@pytest.mark.parametrize("path", PAST_MISTAKES + SYNTHETIC_MISTAKES)
def test_past_and_synthetic_mistakes_are_denied(path: str) -> None:
    reason = checker.violation(path)
    assert reason is not None, f"{path} is no longer rejected by the deny rules"


@pytest.mark.parametrize(
    "path",
    [
        "reports/t6_eval_current.txt",
        "reports/t6_tune_bench.txt",
        "logs/.gitkeep",
        ".env.example",
        "tests/data/2201.07520v1.pdf",
        "tests/data/golden_set.json",
        ".githooks/pre-push",
        ".pre-commit-config.yaml",
        ".github/workflows/ci.yml",
        ".github/workflows/hygiene.yml",
        "assets/image1.png",
        "reports/eval_quality_baseline_20260806_174429.json",
        "reports/rerank_decision_20260810_223130.md",
        "reports/benchmark_result_20260202_155805.csv",
        "reports/query_bench_baseline.json",
        "decisions.tsv",
    ],
)
def test_approved_paths_are_allowed(path: str) -> None:
    assert checker.violation(path) is None, f"approved path {path} got denied"


def test_current_tracked_tree_is_clean() -> None:
    """The live checkout must pass the same check the CI hygiene job runs."""
    output = subprocess.run(
        ["git", "-c", "core.quotePath=false", "ls-files", "-z"],
        cwd=str(ROOT),
        capture_output=True,
        check=True,
        timeout=30,
    )
    paths = [
        p for p in output.stdout.decode("utf-8", errors="replace").split("\0") if p
    ]
    found = checker.violations(paths)
    assert not found, (
        "tracked files are tool/agent state, secrets, or scratch dumps: "
        f"{found}; run python scripts/maintenance/check_tracked_files.py"
    )


def test_current_gitignore_has_no_dangerous_negations() -> None:
    """A ``!`` negation may not re-include a denied family (the 62393c0
    vector); approved exceptions must live in ALLOWED_PATHS instead."""
    text = (ROOT / ".gitignore").read_text(encoding="utf-8")
    found = checker.negation_violations(text)
    assert not found, f".gitignore negations re-include denied state: {found}"


def test_negation_guard_rejects_the_lsp_json_vector() -> None:
    flagged = checker.negation_violations("!.opencode/lsp.json\n")
    assert flagged, "a negation re-including tool state must fail the gate"

    glob_negation = checker.negation_violations("!reports/t6_*.txt\n")
    assert glob_negation, (
        "glob negations that un-ignore a denied family must be exact "
        "ALLOWED_PATHS entries instead"
    )

    allowed = checker.negation_violations(
        "!.env.example\n"
        "!logs/.gitkeep\n"
        "!reports/t6_eval_current.txt\n"
        "!reports/t6_tune_bench.txt\n"
        "!tests/data/\n"
        "!reports/query_bench_baseline.json\n"
    )
    assert not allowed, f"approved negations were flagged: {allowed}"


def test_negation_guard_rejects_glob_evasions() -> None:
    """Char classes, case variants, and ``**/`` prefixes may not hide a family.

    The first checker round expanded only ``*``/``**``, so
    ``!.ulw_notepa[d].md`` (literal hidden in a class), ``!.OpenCode/...``
    (case), ``!**/.opencode/...`` (prefix) and ``!src/.env`` (depth) sailed
    through the negation scan.
    """
    for pattern in (
        "!.ulw_notepa[d].md\n",
        "!.ulw_notepa[a-d].md\n",
        "!.OpenCode/lsp.json\n",
        "!src/.env\n",
        "!**/.opencode/lsp.json\n",
        "!reports/t[0-9]*.txt\n",
    ):
        flagged = checker.negation_violations(pattern)
        assert flagged, f"glob evasion not caught: {pattern.strip()!r}"


def test_ci_parity_declares_one_hygiene_step() -> None:
    steps = ci_parity._build_steps()
    matches = [s for s in steps if s.name == "tracked-files"]
    assert len(matches) == 1
    assert matches[0].group == "hygiene"
    assert "scripts/maintenance/check_tracked_files.py" in matches[0].argv


def test_hygiene_group_is_a_known_single_group_choice() -> None:
    assert ci_parity._parse_args(["--only", "hygiene"]).only == "hygiene"


def test_pre_push_stage_includes_hygiene() -> None:
    """The local hook must run the same tracked-files gate it runs in CI."""
    source = CI_PARITY.read_text(encoding="utf-8")
    assert re.search(
        r"_select_steps\(steps, \[\"static\", \"security\", \"hygiene\"\]\)",
        source,
    ), "pre-push stage no longer selects the hygiene group"


def _workflow_triggers(workflow: dict) -> dict:
    # PyYAML resolves the bare `on:` key to boolean True.
    return workflow.get("on") or workflow.get(True)  # type: ignore[return-value]


def test_hygiene_workflow_is_always_on_and_delegates() -> None:
    workflow = yaml.safe_load(HYGIENE_WF.read_text(encoding="utf-8"))
    triggers = _workflow_triggers(workflow)
    assert isinstance(triggers, dict), "hygiene.yml has no on: trigger block"
    for event in ("push", "pull_request"):
        event_config = triggers.get(event)
        assert isinstance(event_config, dict), f"hygiene.yml has no {event} block"
        assert "paths" not in event_config, (
            "hygiene.yml must not filter by paths: a dotfile-only push runs "
            "no ci.yml job, which is how tracked tool state reached origin"
        )
    runs = [
        step.get("run", "")
        for job in workflow["jobs"].values()
        for step in job.get("steps", [])
    ]
    assert any("ci_parity.py --only hygiene" in run for run in runs), (
        "hygiene.yml must delegate to the ci_parity hygiene group"
    )
