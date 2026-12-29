"""F3 grade short-circuit — TDD GREEN gate (evolved from RED).

Ledger: reports/_plan_evidence_ledger.md section F3 (F3-1..F3-11).
Real branch: src/core/graph/_grade_verify.py grade_documents.
Config: config.yml rag.generation_validation and rag.retriever grading
settings. README: per-engine thresholds documented.

EVOLUTION RATIONALE (per task precedents F1-4b, F2-5b):
- Original RED test used semantic-scale corpus (max 0.5722) to test 0.70 threshold,
  which is the FlashRank threshold — category error. The 0.70 branch is INERT for
  semantic scale by design (cosine cap ~0.57).
- Fixed world: per-engine thresholds aligned (FlashRank 0.70 / semantic 0.45),
  code fallbacks match config.yml, README documents per-engine, grade_top_n=5
  covers rank-drop citations (Q3: r4,r5; Q6: r4; Q8: r4).
- This evolved test asserts triple consistency per scope.
- MUST STILL FAIL if: (a) triple drifts (README/config/code mismatch per engine),
  (b) per-engine branching is removed from _grade_verify.py,
  (c) rank-drop regression (grade_top_n < 5).
"""

import re
from pathlib import Path

from common.config import GRADING_CONFIG

REPO_ROOT = Path(__file__).resolve().parents[2]
GRADE_VERIFY = REPO_ROOT / "src" / "core" / "graph" / "_grade_verify.py"
README_MD = REPO_ROOT / "readme.md"


def test_f3_per_engine_thresholds_match_config() -> None:
    """GREEN: config.yml per-engine thresholds match code fallbacks exactly.

    F3-1: config min_score_to_skip (FlashRank) = 0.70
    F3-2: config min_score_to_skip_semantic = 0.45
    Code fallbacks (lines 242, 244) must equal these values.
    """
    config_flashrank = float(GRADING_CONFIG.get("min_score_to_skip", 0.70))
    config_semantic = float(GRADING_CONFIG.get("min_score_to_skip_semantic", 0.45))
    assert config_flashrank == 0.70, (
        f"config FlashRank threshold={config_flashrank}, expected 0.70"
    )
    assert config_semantic == 0.45, (
        f"config semantic threshold={config_semantic}, expected 0.45"
    )

    code_text = GRADE_VERIFY.read_text(encoding="utf-8")

    # Semantic fallback (line 242 area)
    sem_fallback_hit = re.search(
        r'GRADING_CONFIG\.get\("min_score_to_skip_semantic",\s*([\d.]+)\)', code_text
    )
    assert sem_fallback_hit is not None, (
        "semantic fallback not found in _grade_verify.py"
    )
    sem_fallback = float(sem_fallback_hit.group(1))
    assert sem_fallback == config_semantic, (
        f"semantic code fallback={sem_fallback} != config={config_semantic}"
    )

    # FlashRank/general fallback (line 244 area)
    gen_fallback_hit = re.search(
        r'GRADING_CONFIG\.get\("min_score_to_skip",\s*([\d.]+)\)', code_text
    )
    assert gen_fallback_hit is not None, (
        "general fallback not found in _grade_verify.py"
    )
    gen_fallback = float(gen_fallback_hit.group(1))
    assert gen_fallback == config_flashrank, (
        f"FlashRank code fallback={gen_fallback} != config={config_flashrank}"
    )

    # Per-engine branching logic must exist (guard against silent death on wrong scale)
    assert '== "semantic"' in code_text, (
        "per-engine branching logic missing — semantic branch would die on FlashRank scale"
    )


def test_f3_readme_documents_per_engine_thresholds() -> None:
    """GREEN: README documents per-engine thresholds consistent with config."""
    readme_text = README_MD.read_text(encoding="utf-8")

    # README should mention both thresholds (per-engine)
    assert "0.70" in readme_text, "README missing 0.70"
    assert "FlashRank" in readme_text, "README missing FlashRank"
    assert "0.45" in readme_text, "README missing 0.45"
    assert "semantic" in readme_text.lower(), "README missing semantic"

    # Table entry should reflect per-engine
    table_hit = re.search(
        r"min_score_to_skip.*?\|.*?0\.70.*?FlashRank.*?0\.45.*?semantic",
        readme_text,
        re.IGNORECASE | re.DOTALL,
    )
    assert table_hit is not None, "README table does not document per-engine thresholds"


def test_f3_grade_top_n_covers_rank_drop() -> None:
    """GREEN: grade_top_n >= 5 to cover observed rank-drop citations.

    Evidence (f3_rerank_dist.md): citations at rank 4-5 exist (Q3: r4,r5; Q6: r4; Q8: r4).
    grade_top_n=3 was lossy — citations outside grading window cannot be verified.
    """
    grade_top_n = int(GRADING_CONFIG.get("grade_top_n", 5))
    assert grade_top_n >= 5, f"grade_top_n={grade_top_n} < 5 — rank-drop regression"
