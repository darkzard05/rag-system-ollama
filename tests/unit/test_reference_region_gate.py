"""Keep reference-region transitions single-owned and historically pinned.

The title matcher was shared in ``afa9949``, but the region's open/close
branches still drifted in ``1cbcd54`` and ``5052336``. These tests cover the
observable transitions and reject a return to inline state in the metadata
loop. They run locally and in CI through ``pytest tests/unit``.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from langchain_core.documents import Document

from common.constants import is_reference_section
from core.chunking import _postprocess_metadata

_SRC_ROOT = Path(__file__).resolve().parents[2] / "src"
_CHUNKING_SOURCE = _SRC_ROOT / "core" / "chunking.py"


def _region_flags(chunks: list[tuple[str, str]]) -> list[bool]:
    docs = [
        Document(
            page_content=content,
            metadata={"current_section": section} if section else {},
        )
        for content, section in chunks
    ]
    _postprocess_metadata(docs)
    return [doc.metadata["is_reference"] for doc in docs]


@pytest.mark.parametrize(
    ("chunks", "expected"),
    [
        (
            [("# References\n[1] Paper", ""), ("[2] Next paper", "")],
            [True, True],
        ),
        (
            [("# 12. References ... 14\n[1] Paper", "")],
            [True],
        ),
        (
            [("# 참고문헌\n[1] 논문", "")],
            [True],
        ),
        (
            [("# Reference Frame Transformation\nBody equation", "")],
            [False],
        ),
        (
            [
                ("# References ... 14\nTOC entry only", ""),
                ("## Results\nThe answer lives here", ""),
            ],
            [True, False],
        ),
        (
            [
                ("# References\n[1] Paper", ""),
                ("# Bibliography\n[2] Next paper", ""),
                ("# Reference Frame Transformation\nBody equation", ""),
                ("Body continuation", ""),
            ],
            [True, True, False, False],
        ),
        (
            [
                ("[1] Paper", "REFERENCES"),
                ("[2] Next paper", "REFERENCES"),
                ("The answer lives here", "2 RESULTS"),
            ],
            [True, True, False],
        ),
        (
            [
                ("# References\n[1] Paper", ""),
                ("# Results\nBody", ""),
                ("# Bibliography\n[2] Next paper", ""),
                ("[3] Another paper", ""),
            ],
            [True, False, True, True],
        ),
    ],
    ids=[
        "continuation",
        "numbered-title-with-page",
        "korean-title",
        "body-title-is-not-bibliography",
        "toc-heading-does-not-poison-results",
        "bibliography-stays-open-body-heading-closes",
        "metadata-transition-closes",
        "later-reference-section-reopens",
    ],
)
def test_reference_region_transitions(
    chunks: list[tuple[str, str]], expected: list[bool]
) -> None:
    assert _region_flags(chunks) == expected


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ("REFERENCE", True),
        ("references ... 14", True),
        ("12. Bibliography", True),
        ("참고문헌", True),
        ("Preferred Methods", False),
        ("Reference Frame Transformation", False),
        ("Bibliography of Methods", False),
    ],
)
def test_reference_title_decision_is_exact(title: str, expected: bool) -> None:
    assert is_reference_section(title) is expected


def _postprocess_function(source: str) -> ast.FunctionDef | None:
    tree = ast.parse(source)
    return next(
        (
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
            and node.name == "_postprocess_metadata"
        ),
        None,
    )


def _inline_region_problems(source: str) -> list[str]:
    fn = _postprocess_function(source)
    if fn is None:
        return ["_postprocess_metadata: missing"]

    problems: list[str] = []
    calls = [node for node in ast.walk(fn) if isinstance(node, ast.Call)]
    if not any(
        isinstance(call.func, ast.Name) and call.func.id == "ReferenceRegion"
        for call in calls
    ):
        problems.append("does not construct ReferenceRegion")
    if not any(
        isinstance(call.func, ast.Attribute) and call.func.attr == "update"
        for call in calls
    ):
        problems.append("does not delegate transitions to ReferenceRegion.update")

    for node in ast.walk(fn):
        if isinstance(node, ast.Name) and node.id in {
            "ref_start_idx",
            "prev_section_lower",
            "is_ref_marker",
        }:
            problems.append(f"reintroduces inline state {node.id}")
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "is_reference_section"
        ):
            problems.append("re-derives title transitions inside the metadata loop")
    return sorted(set(problems))


def test_metadata_loop_delegates_every_region_transition() -> None:
    problems = _inline_region_problems(_CHUNKING_SOURCE.read_text(encoding="utf-8"))
    assert not problems, (
        "Reference-region state belongs to core.reference_region.ReferenceRegion; "
        f"do not rebuild it in _postprocess_metadata: {problems}"
    )


def test_gate_rejects_the_pre_fix_inline_state_machine() -> None:
    # Verbatim decision shape from 1cbcd54: sharing the title predicate did not
    # stop the hand-synced open/close branches from disagreeing.
    old_source = """\
def _postprocess_metadata(split_docs):
    ref_start_idx = None
    prev_section_lower = ""
    for i, doc in enumerate(split_docs):
        section_lower = str(doc.metadata.get("section_path", "")).lower()
        is_ref_marker = is_reference_section(section_lower)
        if ref_start_idx is None and is_ref_marker:
            ref_start_idx = i
        elif ref_start_idx is not None and i > ref_start_idx:
            heading = re.match(r"^\\s*#{1,6}\\s+([^\\n]+)", doc.page_content)
            heading_text = heading.group(1).lower() if heading else ""
            _heading_candidate = f"# {heading_text}" if heading_text else ""
            new_section = bool(heading_text) and not any(
                kw in _heading_candidate[:50] for kw in ref_keywords
            )
            section_changed = (
                bool(section_lower)
                and section_lower != prev_section_lower
                and not is_reference_section(section_lower)
            )
            if new_section or section_changed:
                ref_start_idx = None
        prev_section_lower = section_lower
"""
    assert _inline_region_problems(old_source)
