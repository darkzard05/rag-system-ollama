"""The structured prompt's data-boundary rule must cover every guideline.

``structured_output`` defines twelve guidelines, but its data-boundary rule
told the model to ground the answer only on rules 1-8. That silently excluded
the JSON escaping, no-repetition, and anchor-brevity rules. The older nine-rule
prompts are intentionally unaffected.
"""

from __future__ import annotations

from common.config import (
    ANALYSIS_PROTOCOL,
    PROMPT_TEMPLATES_CONFIG,
    TOKEN_ESTIMATION_PROXY,
)


def _data_boundary_line(prompt: str) -> str:
    return next(line for line in prompt.splitlines() if "[Data Boundary]" in line)


def test_structured_output_boundary_covers_all_twelve_guidelines() -> None:
    prompt = str(PROMPT_TEMPLATES_CONFIG["structured_output"])
    assert "12. [Anchor Brevity]" in prompt
    boundary = _data_boundary_line(prompt)
    assert "1~12번 원칙" in boundary
    assert "1~8번 원칙" not in boundary


def test_nine_rule_prompts_keep_their_existing_boundary() -> None:
    for prompt in (TOKEN_ESTIMATION_PROXY, ANALYSIS_PROTOCOL):
        assert "1~8번 원칙" in _data_boundary_line(prompt)
