"""The referenceable-citation criterion has one owner: chat_references.

``is_referenceable`` (a dict carrying a ``doc_id``) was single-sourced in
``7e76f09`` for the renderer's row filter and both status-line counters —
before that fix every consumer re-derived the criterion inline and the
hole-inflated count drifted from the rendered rows. Two more inline copies
of the same criterion survived in the merge/signature paths:
``streaming_core.merge_citations_add``'s dedupe skip and
``reference_plan._citations_signature``'s entry skip both hand-rolled
``not isinstance(cit, dict) or cit.get("doc_id") is None``. A future change
to the criterion (e.g. requiring non-empty page info) would then have to
land in four places at once, and the round-12/13 slot-preservation contract
depends on the dedupe skip matching the rendered-row criterion exactly.

This gate rejects any ``X.get("doc_id") is None``/``is not None`` comparison
in ``src/ui`` outside ``chat_references.py`` and any second definition of
``is_referenceable`` in ``src/``, and pins the owner plus both delegated
consumers' hole behavior.
"""

from __future__ import annotations

import ast
import pathlib
import subprocess

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SRC_ROOT = _ROOT / "src"
_UI_ROOT = _SRC_ROOT / "ui"
_OWNER_REL = "src/ui/components/chat_references.py"


def _criterion_comparisons(source: str) -> list[str]:
    """Return one problem string per inline doc_id-None criterion found."""
    problems: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Compare) or not node.ops:
            continue
        if not all(isinstance(op, (ast.Is, ast.IsNot)) for op in node.ops):
            continue
        sides = [node.left, *node.comparators]
        none_side = any(
            isinstance(side, ast.Constant) and side.value is None for side in sides
        )
        other_side = [
            s for s in sides if not (isinstance(s, ast.Constant) and s.value is None)
        ]
        doc_id_get = any(
            isinstance(side, ast.Call)
            and isinstance(side.func, ast.Attribute)
            and side.func.attr == "get"
            and side.args
            and isinstance(side.args[0], ast.Constant)
            and side.args[0].value == "doc_id"
            for side in other_side
        )
        if none_side and doc_id_get:
            problems.append(
                f"line {node.lineno}: inline doc_id-None referenceable criterion"
                " — use chat_references.is_referenceable"
            )
    return problems


def _second_owner_definitions(source: str) -> list[str]:
    problems: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == "is_referenceable"
        ):
            problems.append(
                f"line {node.lineno}: second definition of is_referenceable()"
                f" — {_OWNER_REL} is the only owner"
            )
    return problems


def test_src_ui_never_rederives_the_referenceable_criterion() -> None:
    violations: list[str] = []
    for path in sorted(_UI_ROOT.rglob("*.py")):
        rel = path.relative_to(_ROOT).as_posix()
        if rel == _OWNER_REL:
            continue
        for problem in _criterion_comparisons(path.read_text(encoding="utf-8")):
            violations.append(f"{rel}:{problem}")
    assert not violations, (
        "Inline referenceable-criterion copies in src/ui (they drift from the "
        "rendered-row criterion the round-12/13 slot pins depend on):\n"
        + "\n".join(violations)
    )


def test_criterion_has_no_second_definition_in_src() -> None:
    violations: list[str] = []
    for path in sorted(_SRC_ROOT.rglob("*.py")):
        rel = path.relative_to(_ROOT).as_posix()
        if rel == _OWNER_REL:
            continue
        for problem in _second_owner_definitions(path.read_text(encoding="utf-8")):
            violations.append(f"{rel}:{problem}")
    assert not violations, "\n".join(violations)


def test_gate_rejects_real_pre_fix_inline_copies() -> None:
    """Proof: the detector fails on the real sources that shipped the copies."""
    streaming = subprocess.check_output(
        ["git", "show", "2654480:src/ui/components/streaming_core.py"],
        cwd=_ROOT,
        text=True,
        encoding="utf-8",
    )
    assert _criterion_comparisons(streaming), "merge_citations_add copy not flagged"

    refs = subprocess.check_output(
        ["git", "show", "2654480:src/ui/components/reference_plan.py"],
        cwd=_ROOT,
        text=True,
        encoding="utf-8",
    )
    assert _criterion_comparisons(refs), "_citations_signature copy not flagged"


def test_detector_spares_unrelated_reads_and_ids() -> None:
    """Non-vacuity control: only the doc_id-None comparison is flagged."""
    neutral = (
        'key = str(cit.get("doc_id"))\n'
        'if item.get("doc_id") not in valid_ids:\n'
        "    continue\n"
        "if page is None:\n"
        "    return None\n"
    )
    assert _criterion_comparisons(neutral) == []


def test_owner_accepts_only_dicts_carrying_a_doc_id() -> None:
    from ui.components.chat_references import is_referenceable

    assert is_referenceable({"doc_id": "d1"}) is True
    assert is_referenceable({"doc_id": 0}) is True
    assert is_referenceable({}) is False
    assert is_referenceable({"doc_id": None}) is False
    assert is_referenceable({"page": 1}) is False
    assert is_referenceable("d1") is False
    assert is_referenceable(None) is False


def test_merge_keeps_holes_and_dedupes_referenceable_citations() -> None:
    """merge_citations_add: {} hole slots survive undeduped; real dups collapse."""
    from ui.components.streaming_core import merge_citations_add

    cit = {"doc_id": "d1", "page": 1, "section": "s", "text_span": "t"}
    merged = merge_citations_add(
        [{}, {}, dict(cit), dict(cit)],
        items=[],
        base_index=0,
        arr_len=None,
    )
    assert merged == [{}, {}, cit]


def test_citation_signature_ignores_holes() -> None:
    """_citations_signature: hole slots never enter the plan-hash signature."""
    from ui.components.reference_plan import _citations_signature

    assert _citations_signature([{}, {}, {"doc_id": None}]) == _citations_signature([])
    assert _citations_signature(
        [{"doc_id": "d1", "page": 1, "text_span": "t"}]
    ) != _citations_signature([])
