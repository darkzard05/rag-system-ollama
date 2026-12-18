"""Fail when tool/agent state or scratch dumps are tracked in git.

Agent sessions repeatedly committed local tool state and scratch dumps, and
two of those pushes bypassed the pre-push hook with ``--no-verify``:
``79debc0`` (``.superpowers/``, ``brainstorm/``, ``.ulw_notepad*``, report
dumps), ``d5864cf`` (``.agents/``, ``.plan_split_expander.md``) and
``62393c0`` (``.opencode/lsp.json``, re-included through a ``!`` negation in
``.gitignore``). Piecemeal ``.gitignore`` lines did not stop it: the paths
were either not yet ignored or explicitly un-ignored.

This checker is the single source of truth for what must never be tracked.
It is deliberately independent of ``.gitignore``:

- ``.gitignore`` only prevents *accidental* staging; ``git add -f`` and
  not-yet-ignored paths sail through it.
- A ``!`` negation in ``.gitignore`` can silently re-include denied state
  (the ``62393c0`` vector), so negations whose de-globbed form matches a
  denied family also fail here. Approved exceptions must be listed in
  ``ALLOWED_PATHS`` below instead of a ``.gitignore`` negation.

The gate runs as the ``tracked-files`` step of ``ci_parity.py`` group
``hygiene``: in the local pre-push hook and in the always-on
``.github/workflows/hygiene.yml`` (no ``paths:`` filter, so a push that
touches only dotfiles still gets gated even though ``ci.yml`` would skip).

Run
---
    python scripts/maintenance/check_tracked_files.py
    python scripts/maintenance/check_tracked_files.py --root <worktree>
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent

# Top-level directories that hold tool/agent state or local workspace dumps.
# First-segment matching only: ``tests/data/`` is legitimate evidence data
# while a top-level ``data/`` is local runtime data.
DENIED_TOP_LEVEL_DIRS: frozenset[str] = frozenset(
    {
        # Agent/session tooling state (79debc0, d5864cf, 62393c0)
        ".agents",
        ".audit",
        ".claude",
        ".codegraph",
        ".gemini",
        ".idea",
        ".model_cache",
        ".omo",
        ".opencode",
        ".playwright-mcp",
        ".repomix",
        ".screenshots",
        ".slim",
        ".streamlit",
        ".superpowers",
        ".vscode",
        "brainstorm",
        "graphify-out",
        # Local runtime data / uploads / experiment workspace
        "data",
        "logs",
        "qa_evidence",
        "uploads",
        "node_modules",
        "htmlcov",
    }
)

# Directory names denied wherever they appear in the path.
DENIED_PATH_SEGMENTS: frozenset[str] = frozenset(
    {
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".venv",
        "venv",
        "node_modules",
    }
)

# (compiled regex over the normalized path, reason). Matched against paths
# with forward slashes. Keep each entry tied to the mistake it rejects.
DENIED_PATH_PATTERNS: tuple[tuple[str, str], ...] = (
    # Secrets / credentials must never enter history.
    (r"^\.env$", "tracked .env carries real credentials; ship .env.example only"),
    (r"^\.cache_hmac_key$", "local HMAC key material"),
    (r"\.(pem|p12)$", "key/certificate material"),
    # Runtime junk and editor/OS scratch.
    (r"\.(pid|swp|tmp|orig|rej)$", "runtime/editor scratch file"),
    (r"\.log$", "local log capture"),
    (r"\.bak[-.]", "local backup snapshot (config.yml.bak-* family)"),
    # Model binaries: huge, regenerable, never reviewable.
    (r"\.(onnx|pt|gguf|safetensors)$", "model binary artifact"),
    # Root-level scratch scripts and notepads (79debc0, d5864cf).
    (
        r"^(debug|fix|find|reproduce|inspect|probe)[_a-z0-9-]*\.py$",
        "root scratch script",
    ),
    (r"^smoke_test\.py$", "root scratch script"),
    (r"^test_(patch_behavior|selectors)\.py$", "root scratch script"),
    (r"^verify_preprocessing\.py$", "root scratch script"),
    (r"^\.(ulw_notepad|plan_)", "agent notepad / plan scratch"),
    (r"^(checklist|context-notes)\.md$", "agent scratch notes"),
    (r"^test_(dummy\.pdf|output\.txt|write\.txt)$", "scratch probe output"),
    (r"^streamlit_.*\.txt$", "Streamlit stdout/stderr capture"),
    (r"^find_chat_selectors\.py$", "root scratch script"),
    # Coverage / diagnostic dumps (local only).
    (r"^\.coverage", "coverage data file"),
    (r"^coverage", "coverage report dump"),
    (r"^cov[_-]", "coverage report dump"),
    (r"^ci_run\.log$", "local CI parity run log"),
    (r"^dom_dump\.html$", "DOM probe dump"),
    (r"^errors\.txt$", "error dump"),
    # reports/: md/json/csv evidence stays tracked by convention; dumps do not.
    (r"^reports/.*\.(png|py|pid|log)$", "reports/ binary or probe dump (79debc0)"),
    (r"^reports/t\d[^/]*\.txt$", "reports/ numbered stdout capture (79debc0)"),
    (r"^reports/(diag|streamlit_|visual_qa_|ui-layout-)", "reports/ local dump family"),
    (r"^reports/f[34][^/]*\.(txt|log|pid|py)$", "reports/ Streamlit process capture"),
    (r"^reports/stash_backups/", "local stash patch backups"),
    (r"^reports/completion_dom_measurements_.*_shots/", "screenshot dump tree"),
    (r"^reports/query_bench(?!_baseline)", "unpinned query-bench run output"),
)

# Exact paths a deny rule would otherwise reject, each with the reason a human
# approved them. New exceptions belong here (with a reason), never in a
# .gitignore negation — a negation un-ignores the family for future junk too.
ALLOWED_PATHS: dict[str, str] = {
    "reports/t6_eval_current.txt": (
        "stdout evidence cited by reports/rerank_decision_20260810_223130.md"
    ),
    "reports/t6_tune_bench.txt": (
        "stdout evidence cited by reports/rerank_decision_20260810_223130.md"
    ),
    "logs/.gitkeep": "placeholder keeping the logs/ directory in the tree",
}


def _normalize(path: str) -> str:
    return path.replace("\\", "/").removeprefix("./").lstrip("/")


def _denied_dir_reason(path: str) -> str | None:
    parts = path.split("/")
    if parts[0] in DENIED_TOP_LEVEL_DIRS:
        return f"'{parts[0]}/' is tool/agent state or local workspace data"
    for segment in parts[:-1]:
        if segment in DENIED_PATH_SEGMENTS or segment.endswith(".egg-info"):
            return f"'{segment}/' is a local cache/tool directory"
    return None


def violation(path: str) -> str | None:
    """Return the deny reason for ``path``, or ``None`` when tracking is fine.

    ``path`` may use backslashes or a leading ``./``; it is normalized first.
    ``ALLOWED_PATHS`` wins over every deny rule so an approved exception can
    never be regressed by a pattern widening.
    """
    normalized = _normalize(path)
    if normalized in ALLOWED_PATHS:
        return None
    if not normalized:
        return None
    dir_reason = _denied_dir_reason(normalized)
    if dir_reason is not None:
        return dir_reason
    for pattern, reason in DENIED_PATH_PATTERNS:
        if re.search(pattern, normalized):
            return reason
    return None


def violations(paths: list[str]) -> list[tuple[str, str]]:
    """Return ``(path, reason)`` for every denied path in ``paths``."""
    found: list[tuple[str, str]] = []
    for path in paths:
        reason = violation(path)
        if reason is not None:
            found.append((path, reason))
    return found


def _de_glob(pattern: str) -> str:
    """Approximate a gitignore glob by a concrete path for deny matching."""
    return pattern.replace("**", "X").replace("*", "X")


def negation_violations(gitignore_text: str) -> list[tuple[str, str]]:
    """Return ``(pattern, reason)`` for ``!`` negations that un-ignore denied
    state (the ``!.opencode/lsp.json`` vector from ``62393c0``).

    A negation whose de-globbed form matches a deny rule must instead be an
    exact, reasoned entry in ``ALLOWED_PATHS``.
    """
    found: list[tuple[str, str]] = []
    for raw_line in gitignore_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or not line.startswith("!"):
            continue
        candidate = _de_glob(_normalize(line[1:]))
        if candidate in ALLOWED_PATHS:
            continue
        reason = violation(candidate)
        if reason is not None:
            found.append((line, reason))
    return found


def tracked_files(root: Path) -> list[str]:
    """List every file tracked in the git repo at ``root``."""
    result = subprocess.run(
        ["git", "-c", "core.quotePath=false", "ls-files", "-z"],
        cwd=str(root),
        capture_output=True,
        check=True,
        timeout=30,
    )
    return [
        path
        for path in result.stdout.decode("utf-8", errors="replace").split("\0")
        if path
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=ROOT_DIR,
        help="Git repo to inspect (defaults to this checkout).",
    )
    parser.add_argument(
        "--gitignore",
        type=Path,
        default=None,
        help=".gitignore to scan for dangerous ! negations (defaults to <root>/.gitignore).",
    )
    args = parser.parse_args(argv)
    root = args.root.resolve()
    gitignore = (
        args.gitignore.resolve() if args.gitignore is not None else root / ".gitignore"
    )

    problems: list[tuple[str, str]] = violations(tracked_files(root))
    if gitignore.is_file():
        problems += [
            (f".gitignore negation {pattern}", reason)
            for pattern, reason in negation_violations(
                gitignore.read_text(encoding="utf-8")
            )
        ]

    if not problems:
        print("[tracked-files] OK: no tool state, secrets, or scratch dumps tracked.")
        return 0

    print(
        f"[tracked-files] FAILED: {len(problems)} tracked path(s) are local "
        "tool state, secrets, or scratch dumps:",
        flush=True,
    )
    for path, reason in problems:
        print(f"[tracked-files]   {path}\n[tracked-files]     rule: {reason}")
    print(
        "[tracked-files]   Fix: git rm --cached <path> (+ .gitignore entry); "
        "approved exceptions go in ALLOWED_PATHS with a reason.",
        flush=True,
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
