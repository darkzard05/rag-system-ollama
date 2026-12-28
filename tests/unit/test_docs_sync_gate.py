"""Gate: the committed key docs stay in sync with their generated sources.

readme.md (TECH_STACK / TEST_COUNTS / SETTINGS / BADGES), scripts/README.md,
and docs/README.md each carry machine-derivable blocks. They drifted
repeatedly because regeneration was a remember-to-run step and the only
automated check (``docs-drift`` in ci_parity.py) runs nightly, not on push:
8da663e, 67eeb6f, c6ccacb, 11fea6d, 3f73bb2, 8c76ec5, 6b1cc12, and 977538b
each had to resync the README test counts after the tree moved, and the block
was stale again at HEAD (it claimed 571 while the generator counts 581)
before this gate landed.

The gate calls the unified sync tool itself
(``scripts/maintenance/update_docs.py::sync_docs``) in check mode against the
live tree, so the same comparison the nightly step runs now blocks a push
whenever a commit changes a source (test files, scripts, docs) without
regenerating. A one-char non-vacuity control and a proof against the real
``977538b^`` stale block keep the comparison honest.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "maintenance" / "update_docs.py"


def _load_update_docs() -> ModuleType:
    """Load the unified sync CLI as a module (it imports sibling update_readme)."""
    spec = importlib.util.spec_from_file_location("_docs_sync_gate_update_docs", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


update_docs = _load_update_docs()
update_readme = update_docs.update_readme


def _test_counts_section() -> object:
    for section in update_readme.SECTIONS:
        if section.marker == "TEST_COUNTS":
            return section
    raise AssertionError("TEST_COUNTS section missing from update_readme.SECTIONS")


def test_committed_key_docs_are_in_sync() -> None:
    """The live tree's generated blocks match the committed docs, byte for byte."""
    drifted = update_docs.sync_docs(ROOT, check=True)
    assert drifted == [], (
        "key docs drifted from their generated sources: "
        + ", ".join(drifted)
        + " — run `python scripts/maintenance/update_docs.py --write` and "
        "commit the result in the same change"
    )


def test_gate_catches_a_one_char_generated_drift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-vacuity control: a changed generated section must be reported as drift.

    Runs the full ``sync_docs`` check path, so it proves the gate itself (not
    just a helper) fails when a generated block no longer matches the docs.
    """
    sections = []
    for section in update_readme.SECTIONS:
        if section.marker == "TEST_COUNTS":
            original = section.producer
            sections.append(
                update_readme.Section(
                    section.name,
                    section.marker,
                    lambda ctx, _o=original: _o(ctx) + " ",
                    section.sources,
                )
            )
        else:
            sections.append(section)
    monkeypatch.setattr(update_readme, "SECTIONS", tuple(sections))

    drifted = update_docs.sync_docs(ROOT, check=True)
    assert any("TEST_COUNTS" in item for item in drifted), drifted


def test_proof_the_real_977538b_stale_block_is_flagged() -> None:
    """The gate's comparison flags the real stale README block that 977538b fixed."""
    stale = subprocess.check_output(
        ["git", "show", "977538b^:readme.md"],
        cwd=ROOT,
        text=True,
        encoding="utf-8",
    )
    section = _test_counts_section()
    stale_block = update_readme._block_text(stale, section)
    # The real shipped mistake: the block claimed 544 unit test files while the
    # generator's recursive count at that revision was 546 (see 977538b).
    assert "544 unit test files" in stale_block

    generated = update_readme._test_counts(update_readme._build_context(ROOT))
    # The gate's comparison (committed block != rendered) flags the stale block.
    assert stale_block != generated
    # The current committed block passes the same comparison.
    current = (ROOT / "readme.md").read_text(encoding="utf-8")
    assert update_readme._block_text(current, section) == generated
