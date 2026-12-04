"""Gate: no silent exception swallowing + no dead lint suppression.

Mirrors the ruff/mypy configuration added in `pyproject.toml`. These tests
fail if someone drops the rules, and `test_ruff_rejects_*` reproduces real
past mistakes (a `try-except-pass`, an unused `# noqa`) and proves the
configured `ruff` invocation rejects them. The same `ruff check .` /
`mypy src` commands run locally and in CI (`scripts/maintenance/ci_parity.py`).
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PYPROJECT = ROOT / "pyproject.toml"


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
            check=False,
        )
        assert proc.returncode != 0 and code in (proc.stdout + proc.stderr)


def test_ruff_rejects_dead_noqa_past_mistake(tmp_path: Path) -> None:
    """Real past mistake: unused `# noqa` (see commit 2831b6c)."""
    proc = _run_ruff_on(tmp_path, "x = 1  # noqa: F401\n", "F,E,RUF100")
    assert proc.returncode != 0 and "RUF100" in (proc.stdout + proc.stderr)
