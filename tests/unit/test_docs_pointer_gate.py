"""Comments and docstrings cite files + symbols, never line-number snapshots.

Mistake class
-------------
A ``file.py:LINE`` citation in a comment, docstring, or agent-instruction doc
is a hand-synced snapshot of a file this repo refactors constantly. It rots on
the next move and then *silently* misleads: the next agent trusts the pointer
and reads the wrong code (or code that no longer exists). The class recurred
as a fix family:

- ``c789a6b`` — "stale pointers, phantom rationale, and unresolvable provenance
  claims": six refreshed line pointers, a citation to a nonexistent
  ``src/core/graph_builder.py`` (the file moved under ``src/core/graph/``), and
  a rationale citing a ``chat_build.py`` button branch removed in ``47a8800``.
- ``c120b33`` — the RULES table itself claimed the wrong build_state ownership.
- ``8c3d578`` — provenance counts in AGENTS.md did not match the real tree.

Even the refreshed pointers drift again: ``c789a6b`` updated the
``vector_cache`` citations to the then-current lines, and the tree moved again
before this gate landed — the ``ui.py``/``_retrieval.py``/``resource_manager.py``
/``model_loader.py`` line citations in the verification script and test
docstrings had all drifted off their targets,
``test_session_routing.py`` cited six generation-flag clears that ``befd529``
had removed from ``src/ui`` entirely, and ``test_warmup_concurrency.py`` cited
``ModelManager._get_semaphore``, a symbol that no longer exists anywhere.
Only the symbol citation (``module.function``) survives the next refactor.

The rule
--------
In comments, docstrings, and agent-instruction markdown: cite the FILE and the
SYMBOL (``retriever_factory.create_vector_store``), never ``FILE.py:LINE``.
Filename-only citations stay allowed — they name the owner, and the symbol
names the location; a line number is a snapshot that guarantees drift.

The detector matches every snapshot spelling, not only the colon form: the
file may be any common code/config/doc suffix (``.py``, ``.md``, ``.yml``,
``.json``, ...), and the line reference may be ``:123`` / ``: 123``,
``#L123``, ``lines 123-130``, or a bare range ``123-130``. Live config and
test-docstring pointers that had already drifted (the ``config.yml`` line cited
for ``search_kwargs.k`` no longer matched the value, and ``_retrieval.py``
range now pointed into ``_precompute_query_embedding``) were replaced with
symbol/config-key citations in the same change.

Scan scope
----------
- ``src/``, non-archive ``scripts/``, ``tests/``: COMMENT tokens (tokenize)
  plus every module/class/def docstring (first-statement string ``ast.Expr``).
  Plain string literals are
  out of scope — the 58 real occurrences this gate was written against were
  all comments/docstrings, and gate proof fixtures legitimately embed source
  snippets as string literals.
- Every tracked ``*.md`` (whole file): the live agent-instruction surface
  (AGENTS.md family, READMEs, docs/architecture, docs/ops, docs/tasks, plans).
- Excluded: ``reports/``, ``docs/superpowers/``, ``docs/uiux/``,
  ``docs/redteam/``, ``scripts/archive/`` — dated historical artifacts and the
  intentional archive, frozen snapshots of past trees (same rationale as the
  text-hygiene gate's ``reports/`` exclusion). Non-UTF-8 files are skipped
  here and policed by the text-hygiene gate.

This module contains no literal pointer (it writes ``FILE.py:LINE``/
``module.py:NNN`` in prose and assembles fixtures from fragments), so it does
not need a self-exclusion.
"""

from __future__ import annotations

import ast
import io
import re
import subprocess
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# Hand-synced line-number snapshots this gate bans, anchored to a file name:
# the colon form (any common code/config/doc suffix, optional space after the
# colon), GitHub ``#L`` anchors, ``line``/``lines`` wording, parenthesized
# ``lines`` wording, and bare numeric range forms. A filename-only mention
# and an arbitrary ``ratio:0.5`` stay clean.
_POINTER_RE = re.compile(
    r"(?P<file>[A-Za-z0-9_./-]+\.(?:py|ts|tsx|js|jsx|md|yml|yaml|json|css|html|sql|rst))"
    r"(?:"
    r"#L\d+(?:-L?\d+)?"
    r"|[ \t]*:[ \t]*\d+(?:-\d+)?"
    r"|[ \t]+lines?[ \t]+\d+(?:-\d+)?"
    r"|[ \t]+\([ \t]*lines?[ \t]+\d+(?:-\d+)?[ \t]*\)"
    r"|[ \t]+\d+(?:-\d+)+(?:/\d+(?:-\d+)+)*"
    r")",
    re.IGNORECASE,
)

# Dated historical artifacts / intentional archive: frozen snapshots of past
# trees, excluded for the same reason reports/ is excluded from text hygiene.
_EXCLUDED_PREFIXES = (
    "reports/",
    "docs/superpowers/",
    "docs/uiux/",
    "docs/redteam/",
    "scripts/archive/",
)

_FIX_MESSAGE = (
    "cite the file + symbol instead (e.g. `manager.SessionManager.add_status_log` "
    "or `retriever_factory.create_vector_store`); a line number is a snapshot "
    "that silently misleads after the next refactor"
)


def _pointer_hits_in_comments_and_docstrings(source: str) -> list[tuple[int, str]]:
    """Return ``(line, matched text)`` for every pointer inside a comment or
    docstring of *source*.

    Comments come from ``tokenize`` (the AST drops them); docstrings are the
    first-statement string ``ast.Expr`` of a module/class/def — a bare
    ``isinstance(body[0], ast.Constant)`` test misses every docstring, because
    the docstring is wrapped in an ``ast.Expr`` node.
    """
    hits: list[tuple[int, str]] = []
    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        if tok.type == tokenize.COMMENT:
            for match in _POINTER_RE.finditer(tok.string):
                hits.append((tok.start[0], match.group(0)))
    for node in ast.walk(ast.parse(source)):
        if not isinstance(
            node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef
        ):
            continue
        body = node.body
        if not body or not isinstance(body[0], ast.Expr):
            continue
        value = body[0].value
        if not (isinstance(value, ast.Constant) and isinstance(value.value, str)):
            continue
        for match in _POINTER_RE.finditer(value.value):
            hits.append((body[0].lineno, match.group(0)))
    return hits


def _tracked_files(suffixes: tuple[str, ...]) -> list[str]:
    """Tracked paths with the given suffixes, via git so scratch/ignored files
    are never scanned (same enumeration as the text-hygiene gate)."""
    out = subprocess.run(
        ["git", "-c", "core.quotePath=false", "ls-files", "-z"],
        cwd=str(ROOT),
        capture_output=True,
        check=True,
    ).stdout.decode("utf-8")
    return [
        p
        for p in out.split("\0")
        if p and p.endswith(suffixes) and not p.startswith(_EXCLUDED_PREFIXES)
    ]


def _read_utf8_or_none(path: Path) -> str | None:
    """Return *path*'s contents decoded as UTF-8, or ``None`` when it is not
    valid UTF-8. Non-UTF-8 files are skipped here (the text-hygiene gate owns
    rejecting them); same helper shape as that gate."""
    try:
        return path.read_bytes().decode("utf-8")
    except (OSError, UnicodeDecodeError):
        return None


def _scan_source(rel: str, source: str) -> list[tuple[int, str]]:
    if rel.endswith(".py"):
        return _pointer_hits_in_comments_and_docstrings(source)
    # Markdown: whole-file scan (md has no comment syntax).
    return [
        (source.count("\n", 0, match.start()) + 1, match.group(0))
        for match in _POINTER_RE.finditer(source)
    ]


def test_no_line_number_pointers_in_comments_docstrings_or_agent_docs() -> None:
    problems: list[str] = []
    for rel in _tracked_files((".py", ".md")):
        source = _read_utf8_or_none(ROOT / rel)
        if source is None:
            continue  # non-UTF-8 files are the text-hygiene gate's jurisdiction
        for lineno, match in _scan_source(rel, source):
            problems.append(f"{rel}:{lineno}: {match} — {_FIX_MESSAGE}")
    assert not problems, (
        "Line-number citations (FILE.py:LINE) in comments/docstrings/agent docs "
        "are hand-synced snapshots that silently mislead after the next "
        "refactor (c789a6b refreshed six of them; the tree drifted again before "
        f"this gate landed). {_FIX_MESSAGE}: {problems}"
    )


# ---------------------------------------------------------------------------
# Proofs: the detector must fail on real past mistakes and synthetic controls.
# ---------------------------------------------------------------------------


def _git_show(rev: str, path: str) -> str:
    return subprocess.run(
        ["git", "show", f"{rev}:{path}"],
        cwd=str(ROOT),
        capture_output=True,
        check=True,
    ).stdout.decode("utf-8")


def test_detector_flags_the_real_pre_fix_sources() -> None:
    """c789a6b^ carried the stale-pointer shapes this gate now rejects."""
    # Stale line citations in production comments (the very citations c789a6b
    # had to refresh — and which drifted again afterwards).
    old_vector_cache = _git_show("c789a6b^", "src/cache/vector_cache.py")
    assert len(_pointer_hits_in_comments_and_docstrings(old_vector_cache)) >= 2
    # A live pointer to a chat_build.py branch removed in 47a8800 (the
    # "phantom rationale" c789a6b rewrote).
    old_i18n = _git_show("c789a6b^", "tests/unit/test_i18n_ssot.py")
    hits = _pointer_hits_in_comments_and_docstrings(old_i18n)
    assert any(match.endswith(":148") for _line, match in hits), hits


def test_detector_catches_both_surface_kinds_and_stays_quiet_on_clean_text() -> None:
    # Comment surface (fixtures assembled from fragments so this module's own
    # source never contains a literal pointer).
    comment_src = "x = 1  # see " + "manager.py" + ":387 for the set() signature\n"
    assert _pointer_hits_in_comments_and_docstrings(comment_src)
    # Docstring surface.
    doc_src = '"""Doc citing ' + "ui.py" + ':120.\n\n"""\nx = 1\n'
    assert _pointer_hits_in_comments_and_docstrings(doc_src)
    # Symbol-only citations stay clean (the required replacement form).
    clean_src = (
        '"""Cite manager.SessionManager.set and ui.components.chat only."""\n'
        "# module.function shape, no line numbers\n"
        "VALUE = 1  # not a pointer: " + "ratio:0.5\n"
    )
    assert _pointer_hits_in_comments_and_docstrings(clean_src) == []
    # Markdown surface.
    assert _scan_source("docs/README.md", "see " + "main.py" + ":99\n")


def test_detector_catches_github_space_range_and_non_python_pointer_shapes() -> None:
    """Every snapshot spelling must fail, not only ``file.py:<digits>``."""
    shapes = {
        "github anchor": "main.py" + "#L120",
        "colon with space": "ui.py" + ": 120",
        "line word": "config.yml" + " line 88",
        "lines range": "check.py" + " lines 70-84",
        "parenthesized lines": "check.py" + " (lines 70-84)",
        "bare range": "generate.py" + " 160-280/458-471",
        "markdown pointer": "plan.md" + " lines 93-114",
        "config pointer": "config.yml" + ":88",
    }
    for name, fragment in shapes.items():
        comment_src = f"x = 1  # see {fragment} here\n"
        assert _pointer_hits_in_comments_and_docstrings(comment_src), name
        assert _scan_source("docs/README.md", f"see {fragment}\n"), name
    # Non-vacuity controls: filename-only mentions, ordinary colon values
    # (ratios/times), and unrelated dotted numbers stay clean.
    clean = (
        '"""see main.py and config.yml for details."""\n'
        "VALUE = 1  # ratio:0.5, py311/3.11\n"
        "x = 1  # run main.py then check result\n"
    )
    assert _pointer_hits_in_comments_and_docstrings(clean) == []
    assert _scan_source("docs/README.md", "see main.py and config.yml only\n") == []


def test_detector_flags_real_pre_fix_non_python_and_range_pointers() -> None:
    """The widened shapes existed live at the parent of this gate change."""
    for rev, rel, expected in (
        (
            "b18313d",
            "scripts/evaluation/check_f1_report.py",
            "_retrieval.py lines 70-84",
        ),
        ("b18313d", "scripts/evaluation/repro_h1_json.py", "config.yml lines 263-333"),
        ("b18313d", "tests/unit/test_f2_candidate_range_red.py", "config.yml:88"),
        (
            "b18313d",
            "tests/unit/test_generate_status_placeholder.py",
            "_generate.py 160-280/458-471",
        ),
    ):
        source = _git_show(rev, rel)
        hits = [
            match for _line, match in _pointer_hits_in_comments_and_docstrings(source)
        ]
        assert any(expected in match for match in hits), (rev, rel, hits)
