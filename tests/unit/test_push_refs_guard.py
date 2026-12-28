"""Push-refspec guard behavior: the tracked pre-push hook must refuse
refspecs that do not target the checked-out HEAD (gates run on that tree),
and must let a HEAD push through to the framework gates."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HELPER = ROOT / "scripts" / "maintenance" / "check_push_refs.py"
HOOK = ROOT / ".githooks" / "pre-push"
PRE_COMMIT_HOOK = ROOT / ".githooks" / "pre-commit"
ZERO = "0" * 40

PROBE_CONFIG = """repos:
-   repo: local
    hooks:
    -   id: probe
        name: probe
        entry: python probe_hook.py
        language: system
        pass_filenames: false
        always_run: true
        stages: [pre-push]
"""


def _git(root: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return result.stdout.strip()


def _build_repo(tmp_path: Path) -> tuple[Path, str, str]:
    """Repo on main (base) with an other branch one commit ahead."""
    root = tmp_path / "repo"
    (root / "scripts" / "maintenance").mkdir(parents=True)
    (root / ".githooks").mkdir(parents=True)
    shutil.copy(HELPER, root / "scripts" / "maintenance" / "check_push_refs.py")
    shutil.copy(HOOK, root / ".githooks" / "pre-push")
    shutil.copy(PRE_COMMIT_HOOK, root / ".githooks" / "pre-commit")
    (root / "probe_hook.py").write_text("print('probe-ok')\n", encoding="utf-8")
    (root / ".pre-commit-config.yaml").write_text(PROBE_CONFIG, encoding="utf-8")
    (root / "a.txt").write_text("a\n", encoding="utf-8")

    _git(root, "init", "-q", "-b", "main")
    _git(root, "config", "user.email", "test@example.com")
    _git(root, "config", "user.name", "Test")
    _git(root, "add", ".")
    _git(root, "commit", "-q", "-m", "base")
    main_tip = _git(root, "rev-parse", "HEAD")
    _git(root, "checkout", "-q", "-b", "other")
    (root / "b.txt").write_text("b\n", encoding="utf-8")
    _git(root, "add", ".")
    _git(root, "commit", "-q", "-m", "other change")
    other_tip = _git(root, "rev-parse", "HEAD")
    _git(root, "checkout", "-q", "main")
    return root, main_tip, other_tip


def _check_refs(root: Path, stdin_text: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "scripts/maintenance/check_push_refs.py"],
        cwd=root,
        input=stdin_text,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )


def test_head_refspec_passes(tmp_path: Path) -> None:
    root, main_tip, _ = _build_repo(tmp_path)

    result = _check_refs(root, f"refs/heads/main {main_tip} refs/heads/main {ZERO}\n")

    assert result.returncode == 0, result.stderr


def test_other_refspec_fails(tmp_path: Path) -> None:
    root, _, other_tip = _build_repo(tmp_path)

    result = _check_refs(
        root, f"refs/heads/other {other_tip} refs/heads/other {ZERO}\n"
    )

    assert result.returncode == 1
    assert "refs/heads/other" in result.stderr


def test_mixed_refspecs_fail(tmp_path: Path) -> None:
    root, main_tip, other_tip = _build_repo(tmp_path)
    lines = (
        f"refs/heads/main {main_tip} refs/heads/main {ZERO}\n"
        f"refs/heads/other {other_tip} refs/heads/other {ZERO}\n"
    )

    result = _check_refs(root, lines)

    assert result.returncode == 1


def test_deletion_and_empty_input_pass(tmp_path: Path) -> None:
    root, _, other_tip = _build_repo(tmp_path)

    deletion = _check_refs(
        root, f"refs/heads/other {ZERO} refs/heads/other {other_tip}\n"
    )
    empty = _check_refs(root, "")

    assert deletion.returncode == 0, deletion.stderr
    assert empty.returncode == 0, empty.stderr


def test_tracked_pre_commit_shim_delegates_to_framework(tmp_path: Path) -> None:
    """The tracked .githooks/pre-commit shim must actually run the
    configured pre-commit hooks: a failing probe hook blocks the commit."""
    root, _, _ = _build_repo(tmp_path)
    (root / "probe_hook.py").write_text(
        "import sys; print('probe-fail'); sys.exit(1)\n", encoding="utf-8"
    )
    (root / ".pre-commit-config.yaml").write_text(
        PROBE_CONFIG.replace("stages: [pre-push]", "stages: [pre-commit]"),
        encoding="utf-8",
    )
    hooks_dir = str(root / ".githooks").replace("\\", "/")
    _git(root, "config", "core.hooksPath", hooks_dir)
    (root / "d.txt").write_text("d\n", encoding="utf-8")
    _git(root, "add", "d.txt", "probe_hook.py", ".pre-commit-config.yaml")

    result = subprocess.run(
        ["git", "commit", "-m", "should be blocked"],
        cwd=root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
        timeout=120,
    )

    assert result.returncode != 0
    assert "probe-fail" in result.stdout + result.stderr


def test_tracked_hook_blocks_wrong_ref_push_allows_head_push(tmp_path: Path) -> None:
    root, _, _ = _build_repo(tmp_path)
    bare = tmp_path / "remote.git"
    bare.mkdir()
    _git(tmp_path, "init", "--bare", "-q", str(bare))
    _git(root, "remote", "add", "origin", bare.as_uri())
    _git(root, "push", "-q", "origin", "main", "other")

    # Advance other with a new commit, then return to main and advance it.
    _git(root, "checkout", "-q", "other")
    (root / "b2.txt").write_text("b2\n", encoding="utf-8")
    _git(root, "add", ".")
    _git(root, "commit", "-q", "-m", "other2")
    other2_tip = _git(root, "rev-parse", "HEAD")
    _git(root, "checkout", "-q", "main")
    (root / "c.txt").write_text("c\n", encoding="utf-8")
    _git(root, "add", ".")
    _git(root, "commit", "-q", "-m", "main2")
    main2_tip = _git(root, "rev-parse", "HEAD")

    hooks_dir = str(root / ".githooks").replace("\\", "/")
    _git(root, "config", "core.hooksPath", hooks_dir)

    wrong = subprocess.run(
        ["git", "push", "origin", "other"],
        cwd=root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
        timeout=120,
    )
    assert wrong.returncode != 0
    assert "check_push_refs" in wrong.stderr + wrong.stdout
    bare_other = subprocess.run(
        ["git", "--git-dir", str(bare), "rev-parse", "refs/heads/other"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert bare_other.stdout.strip() != other2_tip

    right = subprocess.run(
        ["git", "push", "origin", "main"],
        cwd=root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
        timeout=120,
    )
    assert right.returncode == 0, right.stdout + right.stderr
    bare_main = subprocess.run(
        ["git", "--git-dir", str(bare), "rev-parse", "refs/heads/main"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert bare_main.stdout.strip() == main2_tip
