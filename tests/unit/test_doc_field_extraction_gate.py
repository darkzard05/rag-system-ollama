"""Document-or-dict field extraction in src/ui has one owner.

``ui.components.common.doc_page_text`` / ``get_doc_metadata`` are the only
extractors for the dual-format document payload (LangChain ``Document``
attribute style OR persisted dict style). The shape was hand-copied at least
six times before the owners existed — three byte-identical ``page_content``
copies consolidated in ``1b4bfdb`` (two in chat_references.py, one as
``_doc_content`` in reference_plan.py), the ``get_doc_metadata`` copies
consolidated at D2, and two survivors kept drifting after consolidation:
the inline ``doc.get("metadata")/getattr(doc, "metadata", None)`` pair in
reference_plan.py's submission-hash scan (``0c04eb0`` lineage) and the
``getattr(d, "metadata", {})`` pair in ``streaming._docs_have_coords`` —
the latter silently read ``{}`` for dict-format payloads, so a persisted
dict document with coordinates never counted as a cache hit.

This gate rejects any dual-format extraction shape (``.get("page_content")``
/ ``.get("metadata")`` with a constant key, ``getattr(X, "page_content"...)``
/ ``getattr(X, "metadata"...)``, ``hasattr(X, "metadata")``, and
``X["page_content"]``/``X["metadata"]`` subscript reads) anywhere in ``src/ui``
outside the owner module, rejects a second definition of either owner in
``src/``, and pins the owners' behavior across both formats and corrupt
payloads. Dict *construction* with those literal keys (snapshot payloads) is
not an extraction and stays allowed.
"""

from __future__ import annotations

import ast
import pathlib
import subprocess

import pytest

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SRC_ROOT = _ROOT / "src"
_UI_ROOT = _SRC_ROOT / "ui"
_OWNER_REL = "src/ui/components/common.py"
_OWNER_FUNCS = {"doc_page_text", "get_doc_metadata"}
_DUAL_FORMAT_FIELDS = {"page_content", "metadata"}


def _dual_format_extractions(source: str) -> list[str]:
    """Return one problem string per dual-format extraction shape found."""
    problems: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Attribute) and func.attr == "get":
                if (
                    node.args
                    and isinstance(node.args[0], ast.Constant)
                    and node.args[0].value in _DUAL_FORMAT_FIELDS
                ):
                    problems.append(
                        f"line {node.lineno}: .get({node.args[0].value!r}) — "
                        "use ui.components.common.doc_page_text/get_doc_metadata"
                    )
            elif isinstance(func, ast.Name) and func.id in {"getattr", "hasattr"}:
                if (
                    len(node.args) >= 2
                    and isinstance(node.args[1], ast.Constant)
                    and node.args[1].value in _DUAL_FORMAT_FIELDS
                ):
                    problems.append(
                        f"line {node.lineno}: {func.id}(..., "
                        f"{node.args[1].value!r}, ...) — use "
                        "ui.components.common.doc_page_text/get_doc_metadata"
                    )
        elif isinstance(node, ast.Subscript):
            if (
                isinstance(node.slice, ast.Constant)
                and node.slice.value in _DUAL_FORMAT_FIELDS
            ):
                problems.append(
                    f"line {node.lineno}: [ {node.slice.value!r} ] read — use "
                    "ui.components.common.doc_page_text/get_doc_metadata"
                )
    return problems


def _second_owner_definitions(source: str) -> list[str]:
    problems: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name in _OWNER_FUNCS:
                problems.append(
                    f"line {node.lineno}: second definition of {node.name}() — "
                    f"{_OWNER_REL} is the only owner"
                )
    return problems


def _ui_sources():
    for path in sorted(_UI_ROOT.rglob("*.py")):
        rel = path.relative_to(_ROOT).as_posix()
        if rel == _OWNER_REL:
            continue
        yield rel, path.read_text(encoding="utf-8")


def test_src_ui_never_extracts_doc_fields_outside_the_owner() -> None:
    violations: list[str] = []
    for rel, source in _ui_sources():
        for problem in _dual_format_extractions(source):
            violations.append(f"{rel}:{problem}")
    assert not violations, (
        "Document-or-dict field extraction outside ui.components.common "
        "(copies drift: the getattr-only copy in _docs_have_coords silently "
        "missed dict payloads):\n" + "\n".join(violations)
    )


def test_owners_have_no_second_definition_in_src() -> None:
    violations: list[str] = []
    for path in sorted(_SRC_ROOT.rglob("*.py")):
        rel = path.relative_to(_ROOT).as_posix()
        if rel == _OWNER_REL:
            continue
        for problem in _second_owner_definitions(path.read_text(encoding="utf-8")):
            violations.append(f"{rel}:{problem}")
    assert not violations, "\n".join(violations)


def test_gate_rejects_real_pre_fix_extraction_copies() -> None:
    """Proof: the detector fails on the real revisions that shipped copies."""
    old_refs = subprocess.check_output(
        ["git", "show", "1b4bfdb^:src/ui/components/chat_references.py"],
        cwd=_ROOT,
        text=True,
        encoding="utf-8",
    )
    problems = _dual_format_extractions(old_refs)
    assert any("page_content" in problem for problem in problems), problems

    old_plan = subprocess.check_output(
        ["git", "show", "1b4bfdb^:src/ui/components/reference_plan.py"],
        cwd=_ROOT,
        text=True,
        encoding="utf-8",
    )
    problems = _dual_format_extractions(old_plan)
    assert any("page_content" in problem for problem in problems), problems

    # The surviving metadata copy lineage (reference_plan submission scan).
    metadata_copy = subprocess.check_output(
        ["git", "show", "0c04eb0:src/ui/components/reference_plan.py"],
        cwd=_ROOT,
        text=True,
        encoding="utf-8",
    )
    problems = _dual_format_extractions(metadata_copy)
    assert any("metadata" in problem for problem in problems), problems

    # The surviving getattr-only copy in _docs_have_coords (drifted dict
    # payloads to False; removed by the owner delegation).
    coords_copy = subprocess.check_output(
        ["git", "show", "4b47174:src/ui/components/streaming.py"],
        cwd=_ROOT,
        text=True,
        encoding="utf-8",
    )
    problems = _dual_format_extractions(coords_copy)
    assert any("metadata" in problem for problem in problems), problems


def test_detector_spares_construction_and_unrelated_reads() -> None:
    """Non-vacuity control: only extraction shapes are flagged."""
    neutral = (
        "snapshot.append({'page_content': doc_page_text(doc), "
        "'metadata': meta})\n"
        'messages = state["messages"]\n'
        'content = msg.get("content")\n'
        'meta = citation.get("text_span")\n'
    )
    assert _dual_format_extractions(neutral) == []


class _AttrDoc:
    def __init__(self, page_content: str, metadata: dict) -> None:
        self.page_content = page_content
        self.metadata = metadata


def test_owner_handles_both_formats_and_corrupt_payloads() -> None:
    from ui.components.common import doc_page_text, get_doc_metadata

    attr_doc = _AttrDoc("본문", {"file_hash": "h1", "page": 1})
    dict_doc = {"page_content": "본문", "metadata": {"file_hash": "h1", "page": 1}}

    assert doc_page_text(attr_doc) == doc_page_text(dict_doc) == "본문"
    assert (
        get_doc_metadata(attr_doc)
        == get_doc_metadata(dict_doc)
        == {
            "file_hash": "h1",
            "page": 1,
        }
    )

    # Corrupt payloads degrade to empty instead of crashing consumers.
    assert doc_page_text({"page_content": 5}) == ""
    assert doc_page_text(_AttrDoc(None, {})) == ""  # type: ignore[arg-type]
    assert doc_page_text(object()) == ""
    assert doc_page_text(None) == ""
    assert get_doc_metadata({"metadata": "x"}) == {}
    assert get_doc_metadata(_AttrDoc("t", None)) == {}  # type: ignore[arg-type]
    assert get_doc_metadata(object()) == {}
    assert get_doc_metadata(None) == {}


@pytest.mark.parametrize(
    "payload",
    [
        {"page_content": "x", "metadata": {"file_hash": "h"}},
        _AttrDoc("x", {"file_hash": "h"}),
    ],
)
def test_submission_hash_scan_accepts_both_formats(payload: object) -> None:
    """reference_plan 제출-해시 스캔이 dict/attribute 양식 모두에서 해시를 읽는다."""
    from ui.components.common import get_doc_metadata

    assert get_doc_metadata(payload).get("file_hash") == "h"
