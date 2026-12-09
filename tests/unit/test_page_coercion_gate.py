"""Page parsing lives in exactly one place: ``common.utils.strict_page_int``.

The same strict page parse was hand-copied in three modules and drifted:
``ui.components.common.coerce_page`` (c83f62e single-sourced it only inside
``ui/``; 3033dca then fixed the decimal-string form in that copy alone),
``common.utils._strict_page_int`` (highlight metadata), and
``cache.coord_cache._memo_page_int`` (memo boxes). The copies disagreed on
bounds — the UI copy accepted unbounded raw ints while its own float/str
branches capped at 1e18 / 18 digits — so a fix applied to one copy silently
missed the others.

``common.utils.strict_page_int`` now owns the parse. The memo path keeps
its legacy 0-based pages through the explicit ``allow_nonpositive``
parameter instead of a private copy. This gate rejects a second page
parser (page-digit regex or a non-thin page-parse function) outside the
owner, and pins that every former entry point agrees on one corpus.
"""

from __future__ import annotations

import ast
import math
import pathlib
from typing import Any

from cache.coord_cache import _memo_page_int, _valid_annotation_boxes
from common.utils import strict_page_int
from ui.components.common import coerce_page

_SRC_ROOT = pathlib.Path(__file__).resolve().parents[2] / "src"
_OWNER = pathlib.Path("src/common/utils.py")
_PAGE_PARSER_NAMES = {
    "coerce_page",
    "strict_page_int",
    "_strict_page_int",
    "_memo_page_int",
}
_PAGE_REGEX_FRAGMENT = "(?:\\.0+)?"


def _is_thin_wrapper(node: ast.FunctionDef) -> bool:
    """A wrapper is an optional docstring plus one ``return strict_page_int(...)``."""
    body = list(node.body)
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        body = body[1:]
    if len(body) != 1 or not isinstance(body[0], ast.Return):
        return False
    call = body[0].value
    return (
        isinstance(call, ast.Call)
        and isinstance(call.func, ast.Name)
        and call.func.id == "strict_page_int"
    )


def _page_parser_violations(source: str) -> list[str]:
    """Return places that parse a page number without the shared parser."""
    tree = ast.parse(source)
    problems: list[str] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and _PAGE_REGEX_FRAGMENT in node.value
        ):
            problems.append(
                f"line {getattr(node, 'lineno', '?')}: local page-digit regex"
            )
        if (
            isinstance(node, ast.FunctionDef)
            and node.name in _PAGE_PARSER_NAMES
            and not _is_thin_wrapper(node)
        ):
            problems.append(f"line {node.lineno}: local page parser {node.name!r}")
    return problems


def test_only_common_utils_owns_page_parsing() -> None:
    problems: list[str] = []
    for path in _SRC_ROOT.rglob("*.py"):
        rel = path.relative_to(_SRC_ROOT.parent)
        if rel.as_posix() == _OWNER.as_posix():
            continue
        for problem in _page_parser_violations(path.read_text(encoding="utf-8")):
            problems.append(f"{rel.as_posix()}: {problem}")
    assert not problems, (
        "Use common.utils.strict_page_int (allow_nonpositive=True only for "
        f"the coord-cache memo path) instead of parsing pages locally: {problems}"
    )


_CORPUS: list[Any] = [
    True,
    1,
    7,
    0,
    -2,
    1.5,
    2.0,
    float("inf"),
    float("nan"),
    "3",
    " 4 ",
    "2.0",
    "+5",
    "007",
    "1e3",
    "1_0",
    "1.5",
    "1.0000000000000001",
    "9" * 5000,
    10**18,
    10**19,
    1e18,
    None,
    [],
]


def test_all_former_entry_points_agree_on_one_corpus() -> None:
    for raw in _CORPUS:
        assert coerce_page(raw) == strict_page_int(raw), raw
        assert _memo_page_int(raw) == strict_page_int(raw, allow_nonpositive=True), raw


def test_ui_int_branch_is_bounded_like_float_and_str_branches() -> None:
    """The drifted UI copy accepted ``10**19`` as int but capped float/str."""
    assert coerce_page(10**19) is None
    assert coerce_page(10**18) == 10**18
    assert coerce_page("9999999999999999999") is None  # 19 digits
    assert coerce_page(float("inf")) is None
    assert math.isfinite(1e18)
    # Every branch agrees at the bound itself, in every accepted form.
    assert strict_page_int(str(10**18)) == 10**18
    assert strict_page_int(f"+{10**18}") == 10**18
    assert strict_page_int(float(10**18)) == 10**18
    # allow_nonpositive changes the sign policy only, never the magnitude bound.
    assert strict_page_int(10**30, allow_nonpositive=True) is None
    assert strict_page_int(-(10**30), allow_nonpositive=True) is None
    assert strict_page_int(str(10**30), allow_nonpositive=True) is None
    assert strict_page_int("-5") is None
    assert strict_page_int("-5", allow_nonpositive=True) == -5


def test_ranked_doc_indices_uses_the_shared_strict_parser() -> None:
    """Loose ``int()`` here accepted True/2.9/"2_0" as pages; strict does not."""
    from types import SimpleNamespace

    from common.utils import _ranked_doc_indices

    docs = [
        SimpleNamespace(metadata={"page": 1}),
        SimpleNamespace(metadata={"page": 2}),
    ]
    # A boolean citation page is malformed, so no page ranks and the
    # fallback keeps every document instead of narrowing to page 1.
    assert _ranked_doc_indices(docs, [{"page": True}]) == [0, 1]
    assert _ranked_doc_indices(docs, [{"page": "2_0"}]) == [0, 1]
    # A well-formed page citation still narrows to that page.
    assert _ranked_doc_indices(docs, [{"page": 2}]) == [1]


def test_memo_policy_keeps_zero_and_negative_pages_parseable() -> None:
    assert coerce_page(0) is None
    assert coerce_page(-2) is None
    assert _memo_page_int(0) == 0
    assert _memo_page_int(-2) == -2
    assert _memo_page_int("0") == 0
    assert _memo_page_int(1.9) is None
    assert _memo_page_int("1e3") is None


def test_memo_boxes_still_validate_through_the_shared_parser() -> None:
    payload = [{"page": "2.0", "x": 1, "y": 1, "width": 2, "height": 2}]
    valid = _valid_annotation_boxes(payload, 2)
    assert valid is not None
    assert len(valid) == 1
    assert valid[0]["page"] == 2
    # A 0-based legacy page survives only as an equality match, never rendered.
    legacy = [{"page": 0, "x": 1, "y": 1, "width": 2, "height": 2}]
    valid_zero = _valid_annotation_boxes(legacy, 0)
    assert valid_zero is not None
    assert len(valid_zero) == 1


def test_gate_rejects_the_pre_fix_copies() -> None:
    """The gate must fail on both real past implementations, not only today's."""
    old_ui_copy = (
        '_PAGE_DIGITS_RE = re.compile(r"\\+?\\d+(?:\\.0+)?")\n'
        "def coerce_page(value):\n"
        "    if isinstance(value, int):\n"
        "        return value if value >= 1 else None\n"
    )
    old_memo_copy = (
        '_MEMO_PAGE_RE = re.compile(r"\\+?\\d+(?:\\.0+)?")\n'
        "def _memo_page_int(raw_page):\n"
        "    if isinstance(raw_page, int):\n"
        "        return raw_page\n"
    )
    assert _page_parser_violations(old_ui_copy), "old UI copy must be rejected"
    assert _page_parser_violations(old_memo_copy), "old memo copy must be rejected"
