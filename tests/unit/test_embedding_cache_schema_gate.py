"""Gate: the embedding cache entry schema has exactly one owner.

``common.embedding_cache`` owns the ``emb:{model}:{xxh64}`` key scheme,
the whitespace normalization feeding it, and the ``{"vector": ...,
"cache_version": ...}`` payload. Two modules share the on-disk namespace
(semantic chunker + chonkie passthrough), so a hand-copied schema drifts
silently: the P1 fix (``f9792a8``) had to repair a lookup/store
normalization split inside the chunker, and three days later ``8d43a9a``
created the chonkie mirror by hand-copying the schema with no parity
check at all.

Detectors (AST, per file, over ``src/``, ``tests/``, and non-archive
``scripts/``):

1. An f-string (JoinedStr) whose first literal part starts with ``emb:``
   outside the owner — the key-schema copy shape (all four historical
   copies were f-strings).
2. A ``def`` of ``embedding_cache_key`` / ``normalize_embedding_text`` /
   ``embedding_cache_payload`` outside the owner — a second "owner".

Proof: both detectors flag the real ``8d43a9a`` sources (1 chonkie copy,
3 chunker copies) and a reconstructed new-copy shape; the owner's own
source is the non-vacuity control (the detector must fire on it too).
"""

from __future__ import annotations

import ast
import subprocess
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_OWNER_REL = "src/common/embedding_cache.py"
_SCHEMA_FUNCS = frozenset(
    {"embedding_cache_key", "normalize_embedding_text", "embedding_cache_payload"}
)
_OWNER_HINT = (
    "use common.embedding_cache.embedding_cache_key / "
    "normalize_embedding_text / embedding_cache_payload (single owner)"
)


def _schema_violations(source: str) -> list[str]:
    """Return one description per schema-copy shape found in ``source``."""
    tree = ast.parse(source)
    problems: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.JoinedStr):
            first = node.values[0] if node.values else None
            if (
                isinstance(first, ast.Constant)
                and isinstance(first.value, str)
                and first.value.startswith("emb:")
            ):
                problems.append(
                    f"hand-written emb: key f-string at line {node.lineno} — {_OWNER_HINT}"
                )
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name in _SCHEMA_FUNCS:
                problems.append(
                    f"second definition of {node.name}() at line {node.lineno} — "
                    f"{_OWNER_HINT}"
                )
    return problems


def _read_utf8(path: Path) -> str | None:
    """Read a source file, or None when it is not UTF-8 (the text-hygiene
    gate's domain — this gate only parses what it can read)."""
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return None


def _iter_scanned_files() -> list[Path]:
    files: list[Path] = []
    for directory in ("src", "tests"):
        files.extend(sorted((_ROOT / directory).rglob("*.py")))
    scripts = _ROOT / "scripts"
    if scripts.is_dir():
        files.extend(
            path
            for path in sorted(scripts.rglob("*.py"))
            if "archive" not in path.relative_to(scripts).parts
        )
    return files


def test_schema_has_a_single_owner_across_the_tree() -> None:
    """No hand-written emb: key f-string and no second schema-func def
    outside common.embedding_cache."""
    failures: list[str] = []
    for path in _iter_scanned_files():
        rel = path.relative_to(_ROOT).as_posix()
        if rel == _OWNER_REL:
            continue
        source = _read_utf8(path)
        if source is None:
            continue
        for problem in _schema_violations(source):
            failures.append(f"{rel}: {problem}")
    assert not failures, "embedding cache schema copies found:\n" + "\n".join(failures)


def test_detector_fires_on_the_owner_own_source() -> None:
    """Non-vacuity control: the owner legitimately contains the very
    shapes detector 1 and 2 flag, so the detectors cannot be broken-off."""
    owner_source = (_ROOT / _OWNER_REL).read_text(encoding="utf-8")
    violations = _schema_violations(owner_source)
    assert len(violations) >= 4, (
        f"detector went vacuous: owner source yields only {violations}"
    )


def _git_show(rev: str, path: str) -> str:
    return subprocess.check_output(
        ["git", "show", f"{rev}:{path}"], cwd=_ROOT, text=True, encoding="utf-8"
    )


def test_gate_rejects_the_real_mirrored_copies() -> None:
    """8d43a9a created the chonkie mirror by hand-copying the chunker
    schema; the detector must flag every copy at that revision."""
    old_chonkie = _git_show("8d43a9a", "src/core/chonkie_adapter.py")
    old_chunker = _git_show("8d43a9a", "src/core/semantic_chunker.py")
    assert len(_schema_violations(old_chonkie)) >= 1
    assert len(_schema_violations(old_chunker)) >= 3


def test_gate_rejects_a_reconstructed_new_copy() -> None:
    """The next-agent shape: a new module re-deriving the key by hand."""
    reconstructed = """
import xxhash


def embedding_cache_key(model: str, text: str) -> str:
    norm = " ".join(text.split())
    return f"emb:{model}:{xxhash.xxh64(norm.encode()).hexdigest()}"
"""
    assert len(_schema_violations(reconstructed)) >= 2
