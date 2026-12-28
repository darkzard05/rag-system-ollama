"""Refuse pushes whose refspecs do not all target the checked-out HEAD.

Reads git pre-push stdin lines (``<local ref> <local sha> <remote ref>
<remote sha>`` per ref) and exits 1 when any pushed local commit differs
from HEAD: the pre-push gates execute on the checked-out tree, so a
refspec naming another commit would push a tree that was never gated.
Deletions (all-zero local sha) and up-to-date refs carry nothing to gate.
Malformed lines and unresolvable refs fail loud rather than waving through.
"""

from __future__ import annotations

import subprocess
import sys


def _rev_parse(spec: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--verify", spec],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip()


def main() -> int:
    head = _rev_parse("HEAD")
    if head is None:
        print(
            "[check_push_refs] FAILED: cannot resolve HEAD; refusing push.",
            file=sys.stderr,
        )
        return 1

    violations: list[str] = []
    for line in sys.stdin.read().splitlines():
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 4:
            violations.append(f"malformed pre-push line: {line!r}")
            continue
        local_ref, local_sha, remote_ref, remote_sha = parts
        if set(local_sha) == {"0"}:
            continue  # deletion: nothing lands on the remote to gate
        if local_sha == remote_sha:
            continue  # already up to date on the remote
        peeled = _rev_parse(f"{local_sha}^{{commit}}")
        if peeled is None:
            violations.append(f"{local_ref}: cannot resolve {local_sha[:12]}")
        elif peeled != head:
            violations.append(
                f"{local_ref} ({local_sha[:12]}) -> {remote_ref}: "
                f"not the checked-out HEAD ({head[:12]})"
            )

    if violations:
        print(
            "[check_push_refs] FAILED: gates run on the checked-out tree, "
            "but this push also targets:",
            file=sys.stderr,
        )
        for violation in violations:
            print(f"  {violation}", file=sys.stderr)
        print(
            "Push each ref from a checkout of that branch (one refspec "
            "per push), then retry.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
