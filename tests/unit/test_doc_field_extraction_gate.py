"""Document-or-dict field extraction has one owner, repo-wide.

``common.doc_fields.doc_page_text`` / ``get_doc_metadata`` are the only
extractors for the dual-format document payload (LangChain ``Document``
attribute style OR persisted dict style); ``ui.components.common``
re-exports them for existing UI callers. The shape was hand-copied at least
six times before the owners existed — three byte-identical ``page_content``
copies consolidated in ``1b4bfdb`` (two in chat_references.py, one as
``_doc_content`` in reference_plan.py), the ``get_doc_metadata`` copies
consolidated at D2, and two survivors kept drifting after consolidation:
the inline ``doc.get("metadata")/getattr(doc, "metadata", None)`` pair in
reference_plan.py's submission-hash scan (``0c04eb0`` lineage) and the
``getattr(d, "metadata", {})`` pair in ``streaming._docs_have_coords`` —
the latter silently read ``{}`` for dict-format payloads, so a persisted
dict document with coordinates never counted as a cache hit (``4b47174``).

The owners then lived in ``src/ui/components/common.py`` and the gate only
scanned ``src/ui`` — so more copies survived outside the UI (api/
_deps._doc_to_source, core/graph/_grade_verify memo key + rerank engine +
safe score, core/graph/_speculative_gen fingerprint, common/utils
doc_stable_id + highlight paths, core/document_processor loader chunks):
core/api cannot import from ``ui/``, so those copies could never delegate
and kept drifting independently (the getattr-only ``_speculative_gen``
copy hashed the dict repr for dict payloads). The owner moved to
``src/common/doc_fields.py`` and this gate now scans ALL of ``src/``.

The gate rejects any dual-format extraction shape (``.get("page_content")``
/ ``.get("metadata")``, ``.pop``/``.setdefault``/``__getitem__``, ``getattr``/
``hasattr``/``delattr``, ``X["page_content"]``/``X["metadata"]`` subscript
reads, ``dict.get(vars(X), ...)``, and ``operator.itemgetter``/
``attrgetter``/``getitem``) anywhere in ``src/`` outside the owner module.
Keys are resolved through constant f-strings, string concatenation, and
scope-local/module aliases, so a variable key, ``f"{'metadata'}"``, or
``"page_" + "content"`` cannot bypass the detector; except for the pinned
allowlist below —
every entry is a payload that is NOT a document-or-dict (stream events,
cache records, internal chunker structures) or a different contract that
must not be forced through the owner. Entries are rot-checked: an entry
whose function no longer contains the shape fails the gate, so the
allowlist shrinks as copies are removed and never accretes. Dict
*construction* with those literal keys (snapshot payloads) is not an
extraction and stays allowed.
"""

from __future__ import annotations

import ast
import pathlib
import subprocess

import pytest

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SRC_ROOT = _ROOT / "src"
_OWNER_REL = "src/common/doc_fields.py"
_OWNER_FUNCS = {"doc_page_text", "get_doc_metadata"}
_DUAL_FORMAT_FIELDS = {"page_content", "metadata"}

# (rel_path, enclosing_function) -> reason. Each entry must name a non-
# document payload or a distinct contract; the rot check below fails when
# an entry stops matching a real shape in its file.
_ALLOWED_NON_DOCUMENT_READS: dict[tuple[str, str], str] = {
    (
        "src/api/_deps.py",
        "_is_source_document",
    ): "sources-list existence criterion owner (pinned by test_api_doc_to_source_contract); probes shape, reads no field values",
    (
        "src/api/stream_pipeline.py",
        "chunk_to_stream_events",
    ): "duck-typed stream-chunk event fields (documented defensive getattr for SimpleNamespace-style doubles); not a document payload",
    (
        "src/cache/vector_cache.py",
        "_deserialize_docs",
    ): "strict-shape cache-row deserialization: corrupt rows must fail loudly (KeyError) into a cache miss; the owner's silent degradation would construct empty Documents and poison retrieval",
    (
        "src/common/qa_trace.py",
        "_doc_id",
    ): "trace id fallback chain over document-or-chunk payloads (meta=doc fallback for chunk dicts, Mapping support); a different contract from the document field owner",
    (
        "src/core/rag_core.py",
        "_consumer",
    ): "LangGraph astream_events envelope metadata (langgraph_node); not a document payload",
    (
        "src/core/retriever_factory.py",
        "to_lean_documents",
    ): "format-preserving lean reconstruction: rebuilds Document/dict in the original format and passes other payloads through unchanged; the owner intentionally hides the format",
    (
        "src/core/semantic_chunker.py",
        "_extract_metadata_for_chunk",
    ): "internal chunker doc_range structure (start/end/metadata built by the chunker itself); not a dual-format document payload",
    (
        "src/services/optimization/backends.py",
        "from_json_dict",
    ): "disk-cache CacheEntry record payload; not a document payload",
}


def _iter_assignments(node: ast.AST):
    if isinstance(node, ast.Assign):
        yield node.targets, node.value
    elif isinstance(node, (ast.AnnAssign, ast.NamedExpr)) and node.value is not None:
        yield [node.target], node.value


def _constant_string(expr: ast.AST, aliases: dict[str, str]) -> str | None:
    """Resolve a constant string expression, including names and f-strings."""
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        return expr.value
    if isinstance(expr, ast.Name):
        return aliases.get(expr.id)
    if isinstance(expr, ast.JoinedStr):
        parts: list[str] = []
        for part in expr.values:
            if isinstance(part, ast.Constant) and isinstance(part.value, str):
                parts.append(part.value)
            elif isinstance(part, ast.FormattedValue):
                resolved = _constant_string(part.value, aliases)
                if resolved is None:
                    return None
                parts.append(resolved)
            else:
                return None
        return "".join(parts)
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
        left = _constant_string(expr.left, aliases)
        right = _constant_string(expr.right, aliases)
        if left is not None and right is not None:
            return left + right
    return None


def _field_key(expr: ast.AST | None, aliases: dict[str, str]) -> str | None:
    if expr is None:
        return None
    value = _constant_string(expr, aliases)
    return value if value in _DUAL_FORMAT_FIELDS else None


def _scope_parts(scope: ast.AST) -> tuple[list[ast.AST], list[ast.AST]]:
    own: list[ast.AST] = []
    children: list[ast.AST] = []

    def visit(current: ast.AST) -> None:
        if current is not scope:
            if isinstance(
                current, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
            ):
                children.append(current)
                return
            own.append(current)
        for child in ast.iter_child_nodes(current):
            visit(child)

    visit(scope)
    return own, children


def _collect_aliases(nodes: list[ast.AST], base: dict[str, str]) -> dict[str, str]:
    aliases = dict(base)
    for _ in range(8):
        changed = False
        for node in nodes:
            for targets, value in _iter_assignments(node):
                resolved = _constant_string(value, aliases)
                if resolved is None:
                    continue
                for target in targets:
                    if (
                        isinstance(target, ast.Name)
                        and aliases.get(target.id) != resolved
                    ):
                        aliases[target.id] = resolved
                        changed = True
        if not changed:
            break
    return aliases


def _callee_name(callee: ast.AST) -> str:
    if isinstance(callee, ast.Name):
        return callee.id
    if isinstance(callee, ast.Attribute):
        return callee.attr
    return ""


def _check_call(
    node: ast.Call, func: str, aliases: dict[str, str]
) -> tuple[str, str] | None:
    callee = node.func
    name = _callee_name(callee)
    if isinstance(callee, ast.Attribute) and name in {
        "get",
        "pop",
        "setdefault",
        "__getitem__",
        "__contains__",
    }:
        key = _field_key(node.args[0] if node.args else None, aliases)
        if (
            key is None
            and isinstance(callee.value, ast.Name)
            and callee.value.id == "dict"
            and len(node.args) >= 2
        ):
            key = _field_key(node.args[1], aliases)
        if key is not None:
            return (
                func,
                f"line {node.lineno}: .{name}({key!r}) — "
                "use common.doc_fields.doc_page_text/get_doc_metadata",
            )
    if name in {"getattr", "hasattr", "delattr"} and len(node.args) >= 2:
        key = _field_key(node.args[1], aliases)
        if key is not None:
            return (
                func,
                f"line {node.lineno}: {name}(..., {key!r}, ...) — use "
                "common.doc_fields.doc_page_text/get_doc_metadata",
            )
    if name in {"itemgetter", "attrgetter"}:
        for arg in node.args:
            key = _field_key(arg, aliases)
            if key is not None:
                return (
                    func,
                    f"line {node.lineno}: {name}({key!r}) — use "
                    "common.doc_fields.doc_page_text/get_doc_metadata",
                )
    if name == "getitem" and len(node.args) >= 2:
        key = _field_key(node.args[1], aliases)
        if key is not None:
            return (
                func,
                f"line {node.lineno}: getitem(..., {key!r}) — use "
                "common.doc_fields.doc_page_text/get_doc_metadata",
            )
    return None


def _dual_format_extractions(source: str) -> list[tuple[str, str]]:
    """Return one (function, problem) pair per dual-format extraction shape.

    ``function`` is the nearest enclosing function name (``<module>`` for
    top-level code), which keys the allowlist. Keys are resolved through
    constant f-strings, string concatenation, and local/module aliases so
    variable keys and computed keys cannot bypass the detector.
    """
    problems: list[tuple[str, str]] = []
    tree = ast.parse(source)

    def walk_scope(scope: ast.AST, func: str, base: dict[str, str]) -> None:
        own, children = _scope_parts(scope)
        aliases = _collect_aliases(own, base)
        for node in own:
            if isinstance(node, ast.Call):
                problem = _check_call(node, func, aliases)
                if problem is not None:
                    problems.append(problem)
            elif isinstance(node, ast.Subscript):
                key = _field_key(node.slice, aliases)
                if key is not None:
                    problems.append(
                        (
                            func,
                            f"line {node.lineno}: [ {key!r} ] read — "
                            "use common.doc_fields.doc_page_text/get_doc_metadata",
                        )
                    )
        for child in children:
            if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef):
                walk_scope(child, child.name, aliases)
            else:
                walk_scope(child, func, aliases)

    walk_scope(tree, "<module>", {})
    return problems


def _second_owner_definitions(source: str) -> list[str]:
    problems: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if (
            isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
            and node.name in _OWNER_FUNCS
        ):
            problems.append(
                f"line {node.lineno}: second definition of {node.name}() — "
                f"{_OWNER_REL} is the only owner"
            )
    return problems


def _src_sources():
    for path in sorted(_SRC_ROOT.rglob("*.py")):
        rel = path.relative_to(_ROOT).as_posix()
        if rel == _OWNER_REL:
            continue
        yield rel, path.read_text(encoding="utf-8")


def test_src_never_extracts_doc_fields_outside_the_owner() -> None:
    violations: list[str] = []
    for rel, source in _src_sources():
        for func, problem in _dual_format_extractions(source):
            if (rel, func) in _ALLOWED_NON_DOCUMENT_READS:
                continue
            violations.append(f"{rel}::{func} {problem}")
    assert not violations, (
        "Document-or-dict field extraction outside common.doc_fields "
        "(copies drift: the getattr-only _docs_have_coords copy silently "
        "missed dict payloads, the _speculative_gen copy hashed dict "
        "reprs):\n" + "\n".join(violations)
    )


def test_allowlist_entries_are_not_stale() -> None:
    """An allowlisted function must still contain the pinned shape; when a
    copy is removed (or renamed), delete its entry instead of carrying it."""
    stale: list[str] = []
    for rel, func in _ALLOWED_NON_DOCUMENT_READS:
        path = _ROOT / rel
        if not path.is_file():
            stale.append(f"{rel}::{func} (file missing)")
            continue
        funcs = {
            f for f, _ in _dual_format_extractions(path.read_text(encoding="utf-8"))
        }
        if func not in funcs:
            stale.append(f"{rel}::{func} (no matching shape anymore)")
    assert not stale, "stale allowlist entries — remove them:\n" + "\n".join(stale)


def test_owners_have_no_second_definition_in_src() -> None:
    violations: list[str] = []
    for path in sorted(_SRC_ROOT.rglob("*.py")):
        rel = path.relative_to(_ROOT).as_posix()
        if rel == _OWNER_REL:
            continue
        for problem in _second_owner_definitions(path.read_text(encoding="utf-8")):
            violations.append(f"{rel}:{problem}")
    assert not violations, "\n".join(violations)


def test_ui_common_reexports_the_owner_not_a_copy() -> None:
    """ui.components.common must re-export the owner itself, so the UI path
    cannot drift from the repo-wide owner again."""
    from common import doc_fields
    from ui.components import common as ui_common

    assert ui_common.doc_page_text is doc_fields.doc_page_text
    assert ui_common.get_doc_metadata is doc_fields.get_doc_metadata


def test_gate_rejects_real_pre_fix_extraction_copies() -> None:
    """Proof: the detector fails on the real revisions that shipped copies —
    the pre-consolidation UI copies and the post-consolidation survivors
    outside src/ui that the old ui-only gate could not see."""

    def _problems(ref: str, path: str) -> list[tuple[str, str]]:
        source = subprocess.check_output(
            ["git", "show", f"{ref}:{path}"],
            cwd=_ROOT,
            text=True,
            encoding="utf-8",
        )
        return _dual_format_extractions(source)

    # Pre-consolidation UI copies (1b4bfdb lineage).
    problems = _problems("1b4bfdb^", "src/ui/components/chat_references.py")
    assert any("page_content" in problem for _, problem in problems), problems
    problems = _problems("1b4bfdb^", "src/ui/components/reference_plan.py")
    assert any("page_content" in problem for _, problem in problems), problems

    # The surviving metadata copy lineage (reference_plan submission scan).
    problems = _problems("0c04eb0", "src/ui/components/reference_plan.py")
    assert any("metadata" in problem for _, problem in problems), problems

    # The surviving getattr-only copy in _docs_have_coords (drifted dict
    # payloads to False; removed by the owner delegation).
    problems = _problems("4b47174", "src/ui/components/streaming.py")
    assert any("metadata" in problem for _, problem in problems), problems

    # The survivors outside src/ui present at 2f2cc0d (pre-owner-move HEAD):
    # each copy is now delegated to common.doc_fields.
    for rel, field in (
        ("src/api/_deps.py", "page_content"),
        ("src/core/graph/_grade_verify.py", "page_content"),
        ("src/core/graph/_speculative_gen.py", "page_content"),
        ("src/common/utils.py", "metadata"),
        ("src/core/document_processor.py", "metadata"),
        ("src/core/retriever_factory.py", "metadata"),
    ):
        problems = _problems("2f2cc0d", rel)
        assert any(field in problem for _, problem in problems), (rel, problems)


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


def test_detector_catches_variable_computed_pop_vars_and_getter_shapes() -> None:
    """Variable keys, f-string keys, .pop, vars(), and itemgetter are copies."""
    shapes = {
        "variable get": (
            'def f(doc):\n    key = "metadata"\n    return doc.get(key)\n'
        ),
        "module alias subscript": (
            'FIELD = "page_content"\n\n\ndef f(doc):\n    return doc[FIELD]\n'
        ),
        "f-string get": ("def f(doc):\n    return doc.get(f\"{'metadata'}\")\n"),
        "concat subscript": ('def f(doc):\n    return doc["page_" + "content"]\n'),
        "variable getattr": (
            'def f(doc):\n    attr = "page_content"\n'
            "    return getattr(doc, attr, None)\n"
        ),
        "pop": 'def f(doc):\n    return doc.pop("metadata", {})\n',
        "vars get": ('def f(doc):\n    return vars(doc).get("page_content")\n'),
        "dict.get over vars": (
            'def f(doc):\n    return dict.get(vars(doc), "metadata")\n'
        ),
        "itemgetter": (
            "from operator import itemgetter\n\n\n"
            'def f(doc):\n    return itemgetter("metadata")(doc)\n'
        ),
        "operator.itemgetter": (
            "import operator\n\n\n"
            'def f(doc):\n    return operator.itemgetter("page_content")(doc)\n'
        ),
        "attrgetter": (
            "import operator\n\n\n"
            'def f(doc):\n    return operator.attrgetter("metadata")(doc)\n'
        ),
        "operator.getitem": (
            "import operator\n\n\n"
            'def f(doc):\n    return operator.getitem(doc, "metadata")\n'
        ),
        "setdefault": ('def f(doc):\n    return doc.setdefault("metadata", {})\n'),
        "dunder getitem": ('def f(doc):\n    return doc.__getitem__("page_content")\n'),
    }
    for name, source in shapes.items():
        assert _dual_format_extractions(source), name


def test_detector_resolves_aliases_per_scope_and_spares_non_field_keys() -> None:
    """Local aliases do not leak between functions; non-field keys stay clean."""
    scoped = (
        "def flagged(doc):\n"
        '    key = "metadata"\n'
        "    return doc.get(key)\n\n\n"
        "def clean(msg):\n"
        '    key = "content"\n'
        "    return msg.get(key)\n"
    )
    problems = _dual_format_extractions(scoped)
    assert [func for func, _problem in problems] == ["flagged"], problems

    clean = {
        "unrelated variable get": (
            'def f(msg):\n    key = "content"\n    return msg.get(key)\n'
        ),
        "unrelated f-string": ("def f(msg):\n    return msg.get(f\"{'content'}\")\n"),
        "unrelated concat": 'def f(msg):\n    return msg["text" + "_span"]\n',
        "unrelated pop": 'def f(msg):\n    return msg.pop("content", None)\n',
        "other itemgetter": (
            "from operator import itemgetter\n\n\n"
            'def f(row):\n    return itemgetter("content")(row)\n'
        ),
        "shadowed module alias": (
            'KEY = "metadata"\n\n\ndef f(doc):\n'
            '    KEY = "content"\n'
            "    return doc.get(KEY)\n"
        ),
    }
    for name, source in clean.items():
        assert _dual_format_extractions(source) == [], name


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


@pytest.mark.parametrize(
    "payload",
    [
        {"page_content": "x", "metadata": {"doc_id": "d1", "page": 2}},
        _AttrDoc("x", {"doc_id": "d1", "page": 2}),
    ],
)
def test_doc_stable_id_agrees_across_formats(payload: object) -> None:
    """doc_stable_id는 dict/attribute 양식에서 동일한 안정 식별자를 낸다
    (필드 추출 오너 위임 후 포맷 패리티 고정)."""
    from common.utils import doc_stable_id

    assert doc_stable_id(payload) == doc_stable_id(
        {"page_content": "x", "metadata": {"doc_id": "d1", "page": 2}}
    )
    # Corrupt content degrades through the owner instead of crashing.
    assert isinstance(doc_stable_id({"page_content": 5, "metadata": {}}), str)


def test_extract_annotations_degrades_scalar_documents() -> None:
    """The shape probe was removed: scalars/None documents degrade to no
    highlight at the owner boundary instead of crashing the extraction
    (pinned after the probe removal in extract_annotations_from_docs)."""
    from common.utils import extract_annotations_from_docs

    assert extract_annotations_from_docs([None, 5, object(), "text"]) == []
