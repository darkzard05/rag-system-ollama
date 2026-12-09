"""Stale token-cache writes must stay rejected — generation, not identity.

The token-count cache (``core.chunking._embedding_token_counts``) was
fixed twice for the same stale-capture class: ``5e081a7`` stamped the
capture generation at capture *start* so a factory-delayed thread could
never roll back a completed tokenizer swap, and ``b666206`` then found
the write path still rechecked identity only — a capture that went
stale mid-encode could store under a same-object rebind (swap away and
back to the same tokenizer object) and poison the rebound cache. That
second fix shipped with no regression test: deleting the generation
half of the write guard compiles and passes every behavior test that
swaps to a *different* object.

This gate pins both halves: the behavior test below reproduces the
same-object mid-encode rebind against the real code, and the AST checks
reject a write path that drops the generation recheck, the bound gate,
or the capture-start generation stamp. The pre-``b666206`` identity-only
write path is reconstructed and must be rejected.
"""

from __future__ import annotations

import ast
import pathlib
from typing import Any

from core import chunking

_SRC_ROOT = pathlib.Path(__file__).resolve().parents[2] / "src"
_CHUNKING = _SRC_ROOT / "core" / "chunking.py"


def _find_function(tree: ast.AST, name: str) -> ast.AST | None:
    for node in ast.walk(tree):
        if (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == name
        ):
            return node
    return None


def _names(node: ast.AST) -> set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def _stale_write_violations(source: str) -> list[str]:
    """Return missing stale-write guards in a chunking-shaped source."""
    tree = ast.parse(source)
    problems: list[str] = []

    counts_fn = _find_function(tree, "_embedding_token_counts")
    if counts_fn is None:
        return ["_embedding_token_counts missing"]
    compares = [n for n in ast.walk(counts_fn) if isinstance(n, ast.Compare)]
    has_identity_recheck = any(
        isinstance(c.left, ast.Name)
        and c.left.id == "_token_count_cache_tokenizer"
        and any(isinstance(op, ast.Is) for op in c.ops)
        for c in compares
    )
    has_generation_recheck = any(
        isinstance(c.left, ast.Name)
        and c.left.id == "_token_capture_generation"
        and any(isinstance(op, ast.Eq) for op in c.ops)
        and "generation" in _names(c)
        for c in compares
    )
    has_bound_gate = any(
        isinstance(n, ast.BoolOp)
        and isinstance(n.op, ast.And)
        and {"cacheable", "bound"} <= _names(n)
        for n in ast.walk(counts_fn)
    )
    if not has_identity_recheck:
        problems.append("write path lost the tokenizer identity recheck")
    if not has_generation_recheck:
        problems.append("write path lost the capture generation recheck")
    if not has_bound_gate:
        problems.append("write path lost the cacheable-and-bound gate")

    capture_fn = _find_function(tree, "_fresh_tokenizer_capture")
    if capture_fn is None:
        problems.append("_fresh_tokenizer_capture missing")
    else:
        stamp_lines = [
            n.lineno
            for n in ast.walk(capture_fn)
            if isinstance(n, ast.AugAssign)
            and isinstance(n.target, ast.Name)
            and n.target.id == "_token_capture_generation"
        ]
        factory_lines = [
            n.lineno
            for n in ast.walk(capture_fn)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id == "_hf_embedding_tokenizer"
        ]
        if (
            not stamp_lines
            or not factory_lines
            or min(stamp_lines) > min(factory_lines)
        ):
            problems.append(
                "generation is not stamped before the tokenizer factory runs"
            )
    return problems


def test_token_cache_write_path_keeps_generation_and_bound_guards() -> None:
    problems = _stale_write_violations(_CHUNKING.read_text(encoding="utf-8"))
    assert not problems, (
        "Keep the stale-write guards in core.chunking (identity + "
        f"generation recheck under lock, cacheable-and-bound gate): {problems}"
    )


def test_gate_rejects_the_pre_fix_identity_only_write() -> None:
    """The gate must fail on the real pre-b666206 write path, not only today's."""
    old_write_path = (
        "def _embedding_token_counts(texts):\n"
        "    tokenizer, generation = _fresh_tokenizer_capture()\n"
        "    fresh, cacheable = _encode_missing(tokenizer, missing)\n"
        "    if cacheable:\n"
        "        with _token_count_cache_lock:\n"
        "            if _token_count_cache_tokenizer is tokenizer:\n"
        "                cache[text] = count\n"
        "    return []\n"
        "def _fresh_tokenizer_capture():\n"
        "    tokenizer = _hf_embedding_tokenizer()\n"
        "    return tokenizer, 0\n"
    )
    problems = _stale_write_violations(old_write_path)
    assert any("generation recheck" in p for p in problems), problems
    assert any("bound gate" in p for p in problems), problems
    assert any("stamped" in p for p in problems), problems


class _FakeTokenizer:
    def __init__(self, per_char: int) -> None:
        self.per_char = per_char

    def __call__(
        self, texts: list[str], add_special_tokens: bool = False
    ) -> dict[str, list[list[int]]]:
        return {"input_ids": [[0] * (len(t) * self.per_char) for t in texts]}


def test_stale_capture_cannot_store_under_same_object_rebind(monkeypatch: Any) -> None:
    """Mid-encode swap away-and-back to the same object: identity still
    matches at write time, so only the generation recheck can reject the
    stale store (the b666206 scenario, previously untested)."""
    chunking._token_count_cache.clear()
    chunking._token_count_cache_tokenizer = None  # type: ignore[attr-defined]
    chunking._token_capture_generation = 0  # type: ignore[attr-defined]

    tok_main = _FakeTokenizer(1)
    tok_other = _FakeTokenizer(9)
    sequence = iter([tok_main, tok_other, tok_main])
    monkeypatch.setattr(chunking, "_hf_embedding_tokenizer", lambda: next(sequence))

    def rebinding_encode(
        tokenizer: Any, missing: list[str]
    ) -> tuple[dict[str, int], bool]:
        # A concurrent capture swaps to tok_other and back to tok_main
        # (same object) while this call is mid-encode: the cache is
        # cleared twice and the generation advances past our capture.
        other_tok, other_gen = chunking._fresh_tokenizer_capture()
        chunking._acquire_token_cache(other_tok, other_gen)
        back_tok, back_gen = chunking._fresh_tokenizer_capture()
        chunking._acquire_token_cache(back_tok, back_gen)
        return {text: len(text) for text in missing}, True

    monkeypatch.setattr(chunking, "_encode_missing", rebinding_encode)

    assert chunking._embedding_token_counts(["hello"]) == [5]
    # The stale capture returned its own counts but stored nothing under
    # the rebound binding; the next call re-encodes instead of trusting it.
    assert "hello" not in chunking._token_count_cache  # type: ignore[attr-defined]
    assert chunking._token_count_cache_tokenizer is tok_main  # type: ignore[attr-defined]
