"""verify_requirements must fail when a CI-installed requirements file
cannot be resolved by pip -- CI would fail its install step on the same
commit while the old static-only check stayed green."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    os.name != "nt",
    reason="requirements-win.txt resolvability is only provable on Windows",
)

SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "scripts"
    / "maintenance"
    / "verify_requirements.py"
)


def _build_repo(tmp_path: Path, win_extra: str) -> Path:
    root = tmp_path / "repo"
    script_dir = root / "scripts" / "maintenance"
    script_dir.mkdir(parents=True)
    shutil.copy(SCRIPT, script_dir / "verify_requirements.py")
    req_dir = root / "requirements"
    req_dir.mkdir()
    (req_dir / "base.txt").write_text("streamlit==1.66.1\n", encoding="utf-8")
    (req_dir / "windows.txt").write_text("streamlit==1.66.1\n", encoding="utf-8")
    (req_dir / "ci-tools.txt").write_text("pytest==9.2.0\n", encoding="utf-8")
    (root / "requirements.txt").write_text(
        "-r requirements/base.txt\n", encoding="utf-8"
    )
    (root / "requirements-win.txt").write_text(
        "-r requirements/windows.txt\n" + win_extra, encoding="utf-8"
    )
    return root


def _run(root: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            str(root / "scripts" / "maintenance" / "verify_requirements.py"),
        ],
        cwd=root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
        timeout=300,
    )


def test_resolvable_requirements_pass(tmp_path: Path) -> None:
    result = _run(_build_repo(tmp_path, ""))

    assert result.returncode == 0, result.stdout + result.stderr
    assert "Success" in result.stdout


def test_unresolvable_root_requirements_txt_fails(tmp_path: Path) -> None:
    root = _build_repo(tmp_path, "")
    (root / "requirements.txt").write_text(
        "-r requirements/base.txt\nthis-package-does-not-exist-zzzz==0.0.1\n",
        encoding="utf-8",
    )

    result = _run(root)

    assert result.returncode == 1
    assert "[Resolve]" in result.stdout
    assert "requirements.txt" in result.stdout


def test_ci_tools_windows_pin_mismatch_fails(tmp_path: Path) -> None:
    root = _build_repo(tmp_path, "")
    (root / "requirements" / "windows.txt").write_text(
        "streamlit==1.66.1\npytest==8.0.0\n", encoding="utf-8"
    )
    (root / "requirements" / "ci-tools.txt").write_text(
        "pytest==9.2.0\n", encoding="utf-8"
    )

    result = _run(root)

    assert result.returncode == 1
    assert "ci-tools" in result.stdout
    assert "windows" in result.stdout


def test_unresolvable_root_requirements_win_fails(tmp_path: Path) -> None:
    result = _run(_build_repo(tmp_path, "this-package-does-not-exist-zzzz==0.0.1\n"))

    assert result.returncode == 1
    assert "[Resolve]" in result.stdout
    assert "requirements-win.txt" in result.stdout
