"""Observable behavior of the unified docs sync CLI and its failure modes."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[2] / "scripts" / "maintenance" / "update_docs.py"
)

MANAGED_DOCS = ("readme.md", "scripts/README.md", "docs/README.md")


def _load_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("_update_docs_under_test", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


update_docs = _load_module()

README = """# Demo

<!-- TECH_STACK_START -->
managed
<!-- TECH_STACK_END -->

<!-- TEST_COUNTS_START -->
managed
<!-- TEST_COUNTS_END -->

<!-- SETTINGS_START -->
managed
<!-- SETTINGS_END -->

<!-- BADGES_START -->
managed
<!-- BADGES_END -->
"""

REQUIREMENTS = """streamlit==1.66.1
langchain>=1.3.0
langgraph>=1.2.0
pymupdf4llm>=0.3.4
ollama==0.6.1
fastapi==0.133.1
"""

CONFIG = """models:
  default_ollama: "qwen3:4b-instruct-2507-q4_K_M"
  ollama_num_predict: 2048
  num_ctx: 10240
  thinking: false
  embedding_batch_size: "auto"
  allow_concurrent_inference: false
rag:
  retriever:
    min_rerank_chars: 6
    search_kwargs:
      k: 18
    dynamic_top_k:
      max_candidates: 18
  parsing:
    hydration_mode: "precision_clip"
  reranker:
    max_length: 384
  prompts:
    generation_validation:
      over_budget_chars: 1400
      regen_floor_chars: 700
      regen_on_short: true
    grading:
      top_k: 10
      grade_top_n: 5
      min_score_to_skip: 0.70
      min_score_to_skip_semantic: 0.45
"""

CONFIG_PY = """DEFAULT_EMBEDDING_MODEL: str = _get_env(
    "DEFAULT_EMBEDDING_MODEL",
    "nomic-embed-text-v2-moe",
)
"""

SCRIPTS_README = """# Scripts

<!-- SCRIPTS_BENCHMARKS_START -->
managed
<!-- SCRIPTS_BENCHMARKS_END -->

<!-- SCRIPTS_EVALUATION_START -->
managed
<!-- SCRIPTS_EVALUATION_END -->

<!-- SCRIPTS_MAINTENANCE_START -->
managed
<!-- SCRIPTS_MAINTENANCE_END -->

<!-- SCRIPTS_VERIFICATION_START -->
managed
<!-- SCRIPTS_VERIFICATION_END -->

<!-- SCRIPTS_ROOT_TOOLS_START -->
managed
<!-- SCRIPTS_ROOT_TOOLS_END -->
"""

DOCS_README = """# Index

<!-- DOCS_INDEX_START -->
managed
<!-- DOCS_INDEX_END -->
"""

FIXTURE_SCRIPTS = (
    "scripts/benchmarks/alpha.py",
    "scripts/benchmarks/beta.py",
    "scripts/benchmarks/archive/old_bench.py",
    "scripts/evaluation/gamma.py",
    "scripts/maintenance/delta.py",
    "scripts/verification/eps.py",
    "scripts/root_tool.py",
    "scripts/zzz_tool.py",
    "scripts/archive/old_tool.py",
)

FIXTURE_DOCS = (
    "docs/architecture/SYSTEM_OVERVIEW.md",
    "docs/ops/TROUBLESHOOTING.md",
    "docs/superpowers/plans/old_plan.md",
)

SCRIPT_DESCS = {
    "scripts/benchmarks/alpha.py": "Alpha purpose",
    "scripts/benchmarks/beta.py": "Beta purpose",
    "scripts/evaluation/gamma.py": "Gamma purpose",
    "scripts/maintenance/delta.py": "Delta purpose",
    "scripts/verification/eps.py": "Epsilon purpose",
    "scripts/root_tool.py": "Root tool purpose",
    "scripts/zzz_tool.py": "Zzz tool purpose",
}

DOCS_ENTRIES = (
    update_docs.DocsIndexEntry(
        "architecture",
        "architecture/SYSTEM_OVERVIEW.md",
        "System Overview",
        "Overview doc.",
    ),
    update_docs.DocsIndexEntry(
        "ops",
        "ops/TROUBLESHOOTING.md",
        "Troubleshooting",
        "Fix doc.",
    ),
    update_docs.DocsIndexEntry(None, "superpowers/", "Plans and Specs", "History."),
    update_docs.DocsIndexEntry(
        None, "../reports/", "Historical Reports", "Old reports."
    ),
)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    (root / "readme.md").write_text(README, encoding="utf-8")
    (root / "requirements").mkdir(parents=True)
    (root / "requirements" / "base.txt").write_text(REQUIREMENTS, encoding="utf-8")
    (root / "config.yml").write_text(CONFIG, encoding="utf-8")
    config_py = root / "src" / "common" / "config.py"
    config_py.parent.mkdir(parents=True)
    config_py.write_text(CONFIG_PY, encoding="utf-8")
    (root / "src" / "main.py").write_text("", encoding="utf-8")
    (root / "src" / "ui").mkdir()
    (root / "assets").mkdir()
    unit = root / "tests" / "unit"
    unit.mkdir(parents=True)
    (unit / "test_one.py").write_text("def test_one(): pass\n", encoding="utf-8")
    integration = root / "tests" / "integration"
    integration.mkdir(parents=True)
    (integration / "test_two.py").write_text("def test_two(): pass\n", encoding="utf-8")

    (root / "scripts").mkdir()
    (root / "scripts" / "README.md").write_text(SCRIPTS_README, encoding="utf-8")
    (root / "scripts" / "__init__.py").write_text("", encoding="utf-8")
    for rel in FIXTURE_SCRIPTS:
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("VALUE = 1\n", encoding="utf-8")

    (root / "docs").mkdir()
    (root / "docs" / "README.md").write_text(DOCS_README, encoding="utf-8")
    for rel in FIXTURE_DOCS:
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# doc\n", encoding="utf-8")
    return root


@pytest.fixture(autouse=True)
def _fixture_maps(monkeypatch: pytest.MonkeyPatch) -> None:
    """Point the curated maps at the fixture repo instead of the real tree."""
    monkeypatch.setattr(update_docs, "SCRIPT_DESCRIPTIONS", dict(SCRIPT_DESCS))
    monkeypatch.setattr(update_docs, "DOCS_INDEX", DOCS_ENTRIES)
    monkeypatch.setattr(
        update_docs,
        "DOCS_CATEGORY_LABELS",
        {"architecture": "Architecture", "ops": "Operations"},
    )


def _run(root: Path, *args: str) -> int:
    return update_docs.main(["--root", str(root), *args])


def _bytes(root: Path) -> dict[str, bytes]:
    return {rel: (root / rel).read_bytes() for rel in MANAGED_DOCS}


def test_write_converges_all_docs(repo: Path) -> None:
    assert _run(repo, "--write") == 0
    after_first = _bytes(repo)
    assert all(b"managed" not in data for data in after_first.values())

    assert _run(repo, "--write") == 0
    assert _bytes(repo) == after_first


def test_check_is_clean_after_write(repo: Path) -> None:
    assert _run(repo, "--write") == 0
    before = _bytes(repo)

    assert _run(repo, "--check") == 0
    assert _bytes(repo) == before


def test_check_names_drifted_docs_without_writing(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _run(repo, "--write") == 0

    requirements = repo / "requirements" / "base.txt"
    requirements.write_text(
        requirements.read_text(encoding="utf-8").replace(
            "streamlit==1.66.1", "streamlit==9.9.9"
        ),
        encoding="utf-8",
    )
    # write_bytes: text-mode writes would flip LF->CRLF on Windows and the
    # byte comparison below would then flag the test's own edit, not drift.
    scripts_readme = repo / "scripts" / "README.md"
    scripts_readme.write_bytes(
        scripts_readme.read_bytes().replace(b"| Alpha purpose |", b"| hand-edited |")
    )
    before = _bytes(repo)

    assert _run(repo, "--check") == 1
    out = capsys.readouterr().out
    assert "TECH_STACK" in out
    assert "SCRIPTS_BENCHMARKS" in out
    assert _bytes(repo) == before


def test_check_mode_on_managed_placeholders_is_drift_and_writes_nothing(
    repo: Path,
) -> None:
    before = _bytes(repo)

    assert _run(repo, "--check") == 1
    assert _bytes(repo) == before


def test_undocumented_script_fails_the_sync(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _run(repo, "--write") == 0
    (repo / "scripts" / "benchmarks" / "new_tool.py").write_text(
        "VALUE = 1\n", encoding="utf-8"
    )

    assert _run(repo, "--write") == 2
    assert "new_tool.py" in capsys.readouterr().err


def test_description_for_missing_script_fails(
    repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    descs = dict(SCRIPT_DESCS)
    descs["scripts/benchmarks/deleted_tool.py"] = "Gone purpose"
    monkeypatch.setattr(update_docs, "SCRIPT_DESCRIPTIONS", descs)

    assert _run(repo, "--write") == 2
    assert "deleted_tool.py" in capsys.readouterr().err


def test_unlisted_docs_file_fails(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _run(repo, "--write") == 0
    (repo / "docs" / "architecture" / "NEW.md").write_text("# new\n", encoding="utf-8")

    assert _run(repo, "--write") == 2
    assert "NEW.md" in capsys.readouterr().err


def test_index_entry_for_missing_file_fails(
    repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    entries = DOCS_ENTRIES + (
        update_docs.DocsIndexEntry("ops", "ops/GONE.md", "Gone", "Missing."),
    )
    monkeypatch.setattr(update_docs, "DOCS_INDEX", entries)

    assert _run(repo, "--write") == 2
    assert "GONE.md" in capsys.readouterr().err


def test_unknown_docs_category_fails(
    repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    entries = (
        update_docs.DocsIndexEntry(
            "bogus", "architecture/SYSTEM_OVERVIEW.md", "A", "a"
        ),
        update_docs.DocsIndexEntry("bogus", "ops/TROUBLESHOOTING.md", "B", "b"),
    )
    monkeypatch.setattr(update_docs, "DOCS_INDEX", entries)

    assert _run(repo, "--write") == 2
    assert "bogus" in capsys.readouterr().err


def test_archive_init_and_superpowers_are_exempt(repo: Path) -> None:
    # The fixture carries scripts/archive/, scripts/benchmarks/archive/,
    # scripts/__init__.py and docs/superpowers/ without descriptions/entries.
    assert _run(repo, "--write") == 0
    scripts_text = (repo / "scripts" / "README.md").read_text(encoding="utf-8")
    assert "old_tool.py" not in scripts_text
    assert "old_bench.py" not in scripts_text
    assert "__init__" not in scripts_text
    docs_text = (repo / "docs" / "README.md").read_text(encoding="utf-8")
    assert "old_plan.md" not in docs_text


def test_generated_table_shape(repo: Path) -> None:
    assert _run(repo, "--write") == 0
    text = (repo / "scripts" / "README.md").read_text(encoding="utf-8")
    assert "| 도구명 | 용도 |" in text
    assert text.index("**`alpha.py`**") < text.index("**`beta.py`**")
    assert "| **`root_tool.py`** | Root tool purpose |" in text


def test_generated_docs_index_shape(repo: Path) -> None:
    assert _run(repo, "--write") == 0
    text = (repo / "docs" / "README.md").read_text(encoding="utf-8")
    assert "- [**Architecture**](./architecture/)" in text
    assert (
        "  - [System Overview](./architecture/SYSTEM_OVERVIEW.md): Overview doc."
        in text
    )
    assert "- [**Operations**](./ops/)" in text
    assert "  - [Troubleshooting](./ops/TROUBLESHOOTING.md): Fix doc." in text
    assert "- [**Plans and Specs**](./superpowers/): History." in text
    assert "- [**Historical Reports**](../reports/): Old reports." in text


def test_missing_marked_doc_fails(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (repo / "scripts" / "README.md").unlink()

    assert _run(repo, "--write") == 2
    assert "scripts/README.md" in capsys.readouterr().err


def test_broken_marker_fails(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    docs = repo / "docs" / "README.md"
    docs.write_text(
        docs.read_text(encoding="utf-8").replace(
            "<!-- DOCS_INDEX_END -->", "<!-- DOCS_INDEX_GONE -->"
        ),
        encoding="utf-8",
    )

    assert _run(repo, "--write") == 2
    assert "DOCS_INDEX" in capsys.readouterr().err


def test_readme_drift_surfaces_via_update_docs(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The readme sections stay owned by update_readme; update_docs must
    surface their drift through the unified entry point."""
    assert _run(repo, "--write") == 0
    config_py = repo / "src" / "common" / "config.py"
    config_py.write_text(
        config_py.read_text(encoding="utf-8").replace(
            "nomic-embed-text-v2-moe", "nomic-embed-text"
        ),
        encoding="utf-8",
    )

    assert _run(repo, "--check") == 1
    assert "BADGES" in capsys.readouterr().out
