"""Gate: JSON string-escape decoding has one owner.

The same escape-decoding mistake recurred across the streaming and recovery
paths:

- recovery added the full escape table and surrogate-pair handling
  (``fd12108``); the ``final_answer`` key recovery then missed escaped keys
  (``78c4507``);
- the streaming ``final_answer`` extractor kept its own table missing
  ``b``/``f``/``r`` and split surrogate pairs (``67b50f3``) while
  ``_extract_json_string`` already decoded them like ``json.loads``.

Both paths now import ``common.json_escapes``. This gate rejects local
escape tables, duplicate ``_ESCAPE_DECODE``/``json_escapes`` maps, and
hand-rolled surrogate-pair arithmetic outside that owner, and proves the
detector flags the real pre-fix sources.
"""

from __future__ import annotations

import ast
import json
import pathlib
import subprocess

import pytest

from common.final_answer import FinalAnswerExtractor
from common.json_escapes import decode_json_escape
from core.graph._graph_core import _extract_json_string

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SRC_ROOT = _ROOT / "src"
_OWNER = pathlib.Path("src/common/json_escapes.py")
_ESCAPE_TABLE_NAMES = {"_ESCAPE_DECODE", "json_escapes", "JSON_ESCAPE_DECODE"}
_ESCAPE_LETTERS = {"b", "f", "n", "r", "t"}
_SURROGATE_CONSTANTS = {0x10000, 0xD800, 0xDBFF, 0xDC00, 0xDFFF}


def _dict_escape_key_count(node: ast.Dict) -> int:
    hits = 0
    for key in node.keys:
        if (
            isinstance(key, ast.Constant)
            and isinstance(key.value, str)
            and key.value in _ESCAPE_LETTERS
        ):
            hits += 1
    return hits


def _escape_owner_violations(source: str) -> list[str]:
    problems: list[str] = []
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Name) and target.id in _ESCAPE_TABLE_NAMES:
                    problems.append(
                        f"line {node.lineno}: local escape table {target.id}"
                    )
        if isinstance(node, ast.Dict) and _dict_escape_key_count(node) >= 4:
            problems.append(f"line {node.lineno}: local JSON escape map copy")
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, int)
            and not isinstance(node.value, bool)
            and node.value in _SURROGATE_CONSTANTS
        ):
            problems.append(
                f"line {node.lineno}: local surrogate-pair constant {hex(node.value)}"
            )
    return problems


def _git_show(spec: str) -> str:
    return subprocess.check_output(
        ["git", "show", spec], cwd=_ROOT, text=True, encoding="utf-8"
    )


def test_escape_decoding_has_one_owner() -> None:
    problems: list[str] = []
    owner = _OWNER.as_posix()
    for path in sorted(_SRC_ROOT.rglob("*.py")):
        rel = path.relative_to(_ROOT).as_posix()
        if rel == owner:
            continue
        for problem in _escape_owner_violations(path.read_text(encoding="utf-8")):
            problems.append(f"{rel}: {problem}")
    assert not problems, (
        "Use common.json_escapes for JSON string escape decoding and "
        f"surrogate pairs: {problems}"
    )


def _extract_json_string_value(blob: str) -> str:
    quote = blob.index('"', blob.index(":"))
    value, _ = _extract_json_string(blob, quote)
    assert value is not None
    return value


def test_both_extractors_match_json_loads() -> None:
    cases = [
        '{"final_answer": "a\\bb\\fc\\rd\\ne", "citations": []}',
        '{"final_answer": "hello \\ud83d\\ude00 world", "citations": []}',
        '{"final_answer": "a\\ud83db", "citations": []}',
    ]
    for blob in cases:
        truth = json.loads(blob)["final_answer"]
        extractor = FinalAnswerExtractor()
        streamed = extractor.feed(blob) + extractor.finalize()
        assert streamed == truth
        assert _extract_json_string_value(blob) == truth


@pytest.mark.parametrize(
    ("escaped", "expected"),
    [
        ("\\n", "\n"),
        ("\\b", "\b"),
        ("\\u0061", "a"),
        ("\\ud83d\\ude00", "\U0001f600"),
        ("\\ud83d", "\ud83d"),
    ],
)
def test_decode_json_escape_matches_json_loads(escaped: str, expected: str) -> None:
    assert json.loads(f'"{escaped}"') == expected
    decoded = decode_json_escape(f'"{escaped}"', 1)
    assert decoded is not None
    assert decoded[0] == expected


def test_gate_rejects_real_pre_fix_escape_copies() -> None:
    old_final_answer = _git_show("67b50f3^:src/common/final_answer.py")
    old_graph_core = _git_show("67b50f3^:src/core/graph/_graph_core.py")

    fa_problems = _escape_owner_violations(old_final_answer)
    assert any("local escape table _ESCAPE_DECODE" in p for p in fa_problems), (
        fa_problems
    )

    graph_problems = _escape_owner_violations(old_graph_core)
    assert any("local escape table json_escapes" in p for p in graph_problems), (
        graph_problems
    )
    assert any("local JSON escape map copy" in p for p in graph_problems), (
        graph_problems
    )
    assert any("local surrogate-pair constant" in p for p in graph_problems), (
        graph_problems
    )
