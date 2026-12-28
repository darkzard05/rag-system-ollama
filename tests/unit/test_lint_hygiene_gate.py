"""Gate: no silent exception swallowing + no dead lint suppression.

Mirrors the ruff/mypy configuration added in `pyproject.toml`. These tests
fail if someone drops the rules, and `test_ruff_rejects_*` reproduces real
past mistakes (a `try-except-pass`, an unused `# noqa`) and proves the
configured `ruff` invocation rejects them. The same `ruff check .` /
`mypy src` commands run locally and in CI (`scripts/maintenance/ci_parity.py`).
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PYPROJECT = ROOT / "pyproject.toml"
# pyproject excludes tests/ and scripts/ from `ruff check .`; scan them
# explicitly for dead code, dead noqa directives, and silent exception
# swallowing (E722/S110/S112).
# scripts/archive/ is an intentional historical archive with known F401/F841.
DEAD_CODE_RULES = frozenset({"F401", "F841", "RUF100"})
SILENT_SWALLOW_RULES = frozenset({"E722", "S110", "S112"})
EXPLICIT_LINT_RULES = DEAD_CODE_RULES | SILENT_SWALLOW_RULES
EXPLICIT_LINT_PATHS = ("tests", "scripts")
EXPLICIT_LINT_ARCHIVE = "scripts/archive"


def _toml() -> dict:
    return tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))


def test_ruff_selects_silent_swallowing_rules() -> None:
    select = _toml()["tool"]["ruff"]["lint"]["select"]
    for code in ("E722", "S110", "S112"):
        assert code in select, f"ruff select missing {code} (silent swallowing)"


def test_ruff_selects_unused_noqa_rule() -> None:
    select = _toml()["tool"]["ruff"]["lint"]["select"]
    assert "RUF100" in select, "ruff select missing RUF100 (unused noqa)"


def test_ruff_check_typed_exception_enabled() -> None:
    """Typed `except OSError`, not just `except Exception`, must be checked."""
    cfg = _toml()["tool"]["ruff"]["lint"]["flake8-bandit"]
    assert cfg["check-typed-exception"] is True


def test_mypy_warns_unused_ignores() -> None:
    assert _toml()["tool"]["mypy"]["warn_unused_ignores"] is True


def _ruff() -> list[str]:
    found = shutil.which("ruff")
    return [found] if found else [sys.executable, "-m", "ruff"]


def _run_ruff_on(
    tmp_path: Path, source: str, select: str
) -> subprocess.CompletedProcess:
    sample = tmp_path / "sample.py"
    sample.write_text(source, encoding="utf-8")
    return subprocess.run(
        [*_ruff(), "check", str(sample), "--isolated", "--select", select],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )


def test_ruff_rejects_silent_except_pass_past_mistake(tmp_path: Path) -> None:
    """Real past mistake class: `except Exception: pass` (was `S110`)."""
    proc = _run_ruff_on(
        tmp_path, "try:\n    risky()\nexcept Exception:\n    pass\n", "E722,S110,S112"
    )
    assert proc.returncode != 0 and "S110" in (proc.stdout + proc.stderr)


def test_ruff_rejects_bare_except_past_mistake(tmp_path: Path) -> None:
    proc = _run_ruff_on(
        tmp_path, "try:\n    risky()\nexcept:\n    pass\n", "E722,S110,S112"
    )
    assert proc.returncode != 0 and "E722" in (proc.stdout + proc.stderr)


def test_ruff_rejects_typed_except_pass_and_continue(tmp_path: Path) -> None:
    """`except OSError`, not only `except Exception`, must not silently swallow."""
    base = ["--isolated", "--config", "lint.flake8-bandit.check-typed-exception=true"]
    for code, body in (("S110", "pass"), ("S112", "continue")):
        sample = tmp_path / f"sample_{code}.py"
        sample.write_text(
            f"for item in items:\n    try:\n        risky()\n    except OSError:\n        {body}\n",
            encoding="utf-8",
        )
        proc = subprocess.run(
            [*_ruff(), "check", str(sample), *base, "--select", "S110,S112"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        assert proc.returncode != 0 and code in (proc.stdout + proc.stderr)


def test_ruff_rejects_dead_noqa_past_mistake(tmp_path: Path) -> None:
    """Real past mistake: unused `# noqa` (see commit 2831b6c)."""
    proc = _run_ruff_on(tmp_path, "x = 1  # noqa: F401\n", "F,E,RUF100")
    assert proc.returncode != 0 and "RUF100" in (proc.stdout + proc.stderr)


def _explicit_lint_findings(
    paths: list[str], *, extend_exclude: str | None = None
) -> list[tuple[str, int, str, str]]:
    """Run ruff with the project rule selection and keep explicit-lint diagnostics.

    RUF100 must be evaluated against the full configured selection (a narrow
    ``--select`` would misreport real suppressions for other rules as dead).
    """
    argv = [
        *_ruff(),
        "check",
        *paths,
        "--config",
        str(PYPROJECT),
        "--output-format",
        "json",
    ]
    if extend_exclude:
        argv.extend(["--extend-exclude", extend_exclude])
    proc = subprocess.run(
        argv,
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.stdout.strip(), f"ruff produced no JSON output: {proc.stderr}"
    findings: list[tuple[str, int, str, str]] = []
    for diag in json.loads(proc.stdout):
        code = diag.get("code")
        if code not in EXPLICIT_LINT_RULES:
            continue
        filename = Path(diag["filename"])
        try:
            display = filename.resolve().relative_to(ROOT).as_posix()
        except ValueError:
            display = str(filename)
        findings.append(
            (
                display,
                int(diag["location"]["row"]),
                code,
                diag["message"],
            )
        )
    return findings


def test_excluded_paths_have_no_explicit_lint_findings() -> None:
    """tests/ and non-archive scripts/ must pass explicit lint checks.

    pyproject excludes both trees from ``ruff check .``, so dead imports,
    unused patch bindings and stale ``# noqa`` directives accumulated there
    repeatedly (2831b6c, e86190d), and silent exception swallowing persisted
    in tests/scripts. The proof cases below cover the real pre-fix files;
    scripts/archive/ is the intentional historical archive.
    """
    findings = _explicit_lint_findings(
        list(EXPLICIT_LINT_PATHS), extend_exclude=EXPLICIT_LINT_ARCHIVE
    )
    assert not findings, "explicit lint findings outside src/:\n" + "\n".join(
        f"{path}:{row}: {code} {message}" for path, row, code, message in findings
    )


@pytest.mark.parametrize(
    ("revision", "path", "expected_code"),
    [
        ("e86190d^", "tests/unit/conftest.py", "RUF100"),
        ("e86190d^", "tests/unit/test_hydrator_page_failure_isolation.py", "F401"),
        ("e86190d^", "tests/unit/test_ingestion_latency_optimization.py", "F841"),
        ("e86190d^", "tests/unit/test_rag_pipeline.py", "F841"),
        # Silent exception swallowing outside src/ (pre-fix 741e294).
        ("741e294", "scripts/benchmarks/embedding_perf.py", "E722"),
        ("741e294", "scripts/visual_qa_automation.py", "S110"),
        ("741e294", "scripts/maintenance/ci_parity.py", "S110"),
        ("741e294", "tests/integration/test_pipeline_edge_cases.py", "S110"),
        ("741e294", "tests/unit/test_i18n_ssot.py", "S112"),
    ],
)
def test_explicit_lint_rejects_real_past_mistakes(
    tmp_path: Path, revision: str, path: str, expected_code: str
) -> None:
    """The explicit-path lint check fails on real pre-fix revisions."""
    source = subprocess.check_output(
        ["git", "show", f"{revision}:{path}"],
        cwd=ROOT,
        text=True,
        encoding="utf-8",
    )
    sample = tmp_path / Path(path).name
    sample.write_text(source, encoding="utf-8")
    findings = _explicit_lint_findings([str(sample)])
    codes = {code for _, _, code, _ in findings}
    assert expected_code in codes, (
        f"expected {expected_code} on {revision}:{path}, got {findings}"
    )
