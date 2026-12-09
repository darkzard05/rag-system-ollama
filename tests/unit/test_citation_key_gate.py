"""Keep the citations-array key search in one shared locator.

The same "find the real ``citations`` array" problem was fixed separately in
the incremental scanner (``3e7b6da``, ``29c88c3``) and in broken-JSON recovery
(``9b3c31f``, ``df028a8``). The recovery path still used a first-match regex,
so a nested key or a key echoed inside ``final_answer`` recovered fake
citations that the scanner already rejected.

``core.graph._citation_keys`` now owns the search. This gate fails any other
module that re-implements it, and the behavior tests below pin the two decoys
that the old recovery path regressed on.
"""

from __future__ import annotations

import ast
import inspect
import pathlib

from core.graph._citation_keys import CITATIONS_KEY, find_citations_array_key
from core.graph._graph_core import _recover_citations
from core.graph._partial_citations import PartialCitationScanner

_SRC_ROOT = pathlib.Path(__file__).resolve().parents[2] / "src"
_OWNER = pathlib.Path("src/core/graph/_citation_keys.py")
_KEY_LITERAL = '"citations"'
_SEARCH_FUNCS = {
    "find",
    "rfind",
    "index",
    "rindex",
    "search",
    "match",
    "finditer",
    "fullmatch",
    "compile",
}


def _key_search_violations(source: str) -> list[str]:
    """Return places that locate the citations key without the shared locator.

    A membership test (``'"citations"' in blob``) is a shape check, not a
    locator, so only an assigned key constant or a search/regex argument counts.
    """
    tree = ast.parse(source)
    problems: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            value = node.value
            if (
                isinstance(value, ast.Constant)
                and isinstance(value.value, str)
                and value.value == _KEY_LITERAL
            ):
                problems.append(f"line {getattr(node, 'lineno', '?')}: key constant")
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        if node.func.attr not in _SEARCH_FUNCS:
            continue
        if not node.args:
            continue
        arg = node.args[0]
        if (
            isinstance(arg, ast.Constant)
            and isinstance(arg.value, str)
            and "citations" in arg.value
        ):
            problems.append(
                f"line {getattr(node, 'lineno', '?')}: {node.func.attr}(...) search"
            )
    return problems


def test_only_citation_keys_owns_the_key_search() -> None:
    problems: list[str] = []
    for path in _SRC_ROOT.rglob("*.py"):
        rel = path.relative_to(_SRC_ROOT.parent)
        if rel.as_posix() == _OWNER.as_posix():
            continue
        for problem in _key_search_violations(path.read_text(encoding="utf-8")):
            problems.append(f"{rel.as_posix()}: {problem}")
    assert not problems, (
        "Use core.graph._citation_keys "
        "(find_citations_array_key / CitationsArrayKeyLocator) instead of "
        f"searching for the citations key locally: {problems}"
    )


def test_streaming_and_recovery_share_the_locator() -> None:
    scanner = (_SRC_ROOT / "core" / "graph" / "_partial_citations.py").read_text(
        encoding="utf-8"
    )
    recovery = inspect.getsource(_recover_citations)
    assert "CitationsArrayKeyLocator" in scanner
    assert "find_citations_array_key" in recovery


def test_locator_returns_the_last_key_not_the_first() -> None:
    blob = (
        '{"meta": {"citations": [{"doc_id": "nested"}]}, '
        '"final_answer": "See", "citations": [{"doc_id": "real"}]}'
    )
    assert find_citations_array_key(blob) == blob.rfind(CITATIONS_KEY)


def test_recovery_ignores_nested_citations_key() -> None:
    blob = (
        '{"meta": {"citations": [{"doc_id": "fake", "anchor": "x"}]}, '
        '"final_answer": "See", "citations": '
        '[{"doc_id": "real", "anchor": "y"}]}'
    )
    assert _recover_citations(blob) == [{"doc_id": "real", "anchor": "y"}]


def test_recovery_ignores_citations_key_echoed_in_answer() -> None:
    blob = (
        '{"final_answer": "See "citations": [{"doc_id": "fake", "anchor": "x"}]'
        ' here", "citations": [{"doc_id": "real", "anchor": "y"}]}'
    )
    assert _recover_citations(blob) == [{"doc_id": "real", "anchor": "y"}]


def test_recovery_ignores_decoy_key_after_the_real_array() -> None:
    """A `"citations": [` token echoed in a trailing field after the real array
    must not win, and a `"doc_id"` outside the real array is not recovered."""
    blob = (
        '{"final_answer": "hi", "citations": [{"doc_id": "real", "anchor": "a"}], '
        '"note": "see "citations": [{"doc_id": "fake", "anchor": "b"}]"}'
    )
    assert _recover_citations(blob) == [{"doc_id": "real", "anchor": "a"}]


def test_recovery_ignores_trailing_garbage_after_the_real_array() -> None:
    blob = (
        '{"final_answer": "ok", "citations": [{"doc_id": "real"}]} '
        'trailing "citations": [{"doc_id": "fake"}]'
    )
    assert _recover_citations(blob) == [{"doc_id": "real", "anchor": ""}]


def test_recovery_ignores_comma_prefixed_decoy_inside_answer() -> None:
    """A `,` inside a string value is not structural object-key position."""
    blob = (
        '{"citations": [{"doc_id": "real", "anchor": "a"}], '
        '"final_answer": "see, "citations": [{"doc_id": "fake", "anchor": "b"}] end"}'
    )
    assert _recover_citations(blob) == [{"doc_id": "real", "anchor": "a"}]


def test_recovery_ignores_brace_prefixed_decoy_inside_answer() -> None:
    """A `{` inside a string value is not structural object-key position."""
    blob = (
        '{"citations": [{"doc_id": "real", "anchor": "a"}], '
        '"final_answer": "format is {"citations": [{"doc_id": "fake", "anchor": "b"}]}."}'
    )
    assert _recover_citations(blob) == [{"doc_id": "real", "anchor": "a"}]


def test_locator_ignores_decoy_inside_answer_string() -> None:
    blob = (
        '{"citations": [{"doc_id": "real"}], '
        '"final_answer": "see, "citations": [{"doc_id": "fake"}]"}'
    )
    assert find_citations_array_key(blob) == blob.find(CITATIONS_KEY)


def test_streaming_scanner_ignores_decoy_inside_answer_string() -> None:
    blob = (
        '{"citations": [{"doc_id": "real", "anchor": "a"}], '
        '"final_answer": "see, "citations": [{"doc_id": "fake", "anchor": "b"}] end"}'
    )
    events = PartialCitationScanner().feed(blob)
    assert [obj["doc_id"] for _, obj in events] == ["real"]


def test_incremental_locator_finds_key_split_at_every_boundary() -> None:
    """The resume margin must never skip a key straddling a feed boundary,
    in literal or ``\\u``-escaped form, at any split point."""
    from core.graph._citation_keys import CitationsArrayKeyLocator

    blobs = [
        '{"final_answer": "x", "citations": [{"doc_id": "r"}], "z": 1}',
        '{"final_answer": "x", "cit\\u0061tions": [{"doc_id": "r"}], "z": 1}',
        '{"final_answer": "x", "\\u0063\\u0069\\u0074\\u0061\\u0074\\u0069'
        '\\u006f\\u006e\\u0073": [{"doc_id": "r"}], "z": 1}',
    ]
    for blob in blobs:
        expected = find_citations_array_key(blob)
        assert expected is not None
        for split in range(len(blob) + 1):
            locator = CitationsArrayKeyLocator()
            # The scanner locks on the first non-None return; a key already
            # returned by the prefix feed is not returned again.
            locked = locator.find(blob[:split], final=False)
            if locked is None:
                locked = locator.find(blob, final=False)
            assert locked == expected, f"split={split} blob={blob!r}"


def test_gate_rejects_the_pre_fix_searches() -> None:
    """The gate must fail on both real past implementations, not only today's."""
    old_recovery = (
        "citations_key = re.search(r'\"citations\"\\s*:\\s*\\[', blob)\n"
        "search_from = citations_key.end() if citations_key else 0"
    )
    old_scanner = (
        "_CITATIONS_KEY = '\"citations\"'\n"
        "idx = accumulated.find(_CITATIONS_KEY, search_from)"
    )
    assert _key_search_violations(old_recovery), "old recovery regex must be rejected"
    assert _key_search_violations(old_scanner), "old scanner constant must be rejected"
