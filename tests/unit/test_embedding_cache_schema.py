"""Embedding cache entry schema pins (``common.embedding_cache`` owner).

The schema class burned three times inside hand-copied versions of the
key/normalization/payload (evidence in the owner module docstring):

- P1 (``f9792a8``): lookup keyed on normalized text, store keyed on raw
  text — a whitespace difference alone caused a permanent miss.
- round-6: nameless embedders collapsed into one shared model bucket and
  served each other's cached vectors.
- round-9 (``9d9b0b8``): non-finite embedder outputs were cached and
  served; the fix shipped with a comment pin but NO behavior test, so
  removing the guard would not fail CI. This file adds that missing pin.

Every proof below runs against a real past revision (or the verbatim
pre-fix expressions) and fails on the pre-fix source.
"""

from __future__ import annotations

import ast
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import xxhash
from langchain_core.embeddings import Embeddings

from common.embedding_cache import (
    CACHE_VERSION,
    embedding_cache_key,
    embedding_cache_payload,
    normalize_embedding_text,
)
from core.semantic_chunker import EmbeddingBasedSemanticChunker

_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Owner corpus
# ---------------------------------------------------------------------------


def test_normalize_collapses_whitespace_and_is_idempotent() -> None:
    assert normalize_embedding_text("  a\t b \n c  ") == "a b c"
    once = normalize_embedding_text("a  b")
    assert normalize_embedding_text(once) == once


def test_key_is_deterministic_and_normalizes_internally() -> None:
    # P1 contract: raw text and its normalized form must produce the SAME
    # key — the owner normalizes internally, so callers cannot diverge.
    key = embedding_cache_key("m", "alpha   beta")
    assert key == embedding_cache_key("m", "alpha beta")
    assert key == embedding_cache_key("m", normalize_embedding_text("alpha \t beta"))


def test_key_is_scoped_per_model() -> None:
    # round-6 contract: the model identity is part of the key namespace —
    # two embedders must never share cache entries.
    assert embedding_cache_key("model-a", "x") != embedding_cache_key("model-b", "x")


def test_payload_shape_pins_version() -> None:
    payload = embedding_cache_payload([0.1, 0.2])
    assert payload == {"vector": [0.1, 0.2], "cache_version": CACHE_VERSION}
    assert CACHE_VERSION == "1.0"


# ---------------------------------------------------------------------------
# Round-9 behavior pins (the missing tests for 9d9b0b8)
# ---------------------------------------------------------------------------


class _StubEmbeddings(Embeddings):
    """Returns fixed vectors (one per input text), ignoring the inputs."""

    def __init__(self, vectors: list[list[float]]) -> None:
        self._vectors = vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [list(vec) for vec in self._vectors]

    def embed_query(self, text: str) -> list[float]:
        return list(self._vectors[0])


class _RecordingCacheManager:
    """Records every get/set key and payload the chunker touches."""

    def __init__(self) -> None:
        self.get_keys: list[str] = []
        self.set_calls: list[tuple[str, Any]] = []
        self._store: dict[str, Any] = {}

    async def get(self, key: str) -> Any | None:
        self.get_keys.append(key)
        return self._store.get(key)

    async def set(
        self,
        key: str,
        value: Any,
        ttl_seconds: float = 0,
        persist_to_disk: bool = True,
    ) -> None:
        self.set_calls.append((key, value))
        self._store[key] = value


def _make_chunker(
    embedder: Embeddings, cache: _RecordingCacheManager
) -> EmbeddingBasedSemanticChunker:
    return EmbeddingBasedSemanticChunker(
        embedder=embedder,
        batch_size=64,
        cache_manager=cache,
        min_chunk_size=0,
        max_chunk_size=500,
    )


def test_as_valid_vector_rejects_non_finite() -> None:
    nan_vec: list[float] = [float("nan"), 0.0, 0.0]
    inf_vec: list[float] = [float("inf"), 0.0, 0.0]
    assert EmbeddingBasedSemanticChunker._as_valid_vector(nan_vec) is None
    assert EmbeddingBasedSemanticChunker._as_valid_vector(inf_vec) is None
    valid = EmbeddingBasedSemanticChunker._as_valid_vector([1.0, 0.0, 0.0])
    assert valid is not None
    assert np.all(np.isfinite(valid))


@pytest.mark.asyncio
async def test_get_embeddings_zero_fills_non_finite_and_skips_cache() -> None:
    """round-9 pin: a non-finite embedder output is zero-filled in the
    result matrix and never written to the cache."""
    cache = _RecordingCacheManager()
    chunker = _make_chunker(
        _StubEmbeddings([[1.0, 0.0, 0.0], [float("nan"), 0.0, 0.0]]), cache
    )

    matrix = await chunker._get_embeddings(["alpha", "beta"])

    assert matrix.shape == (2, 3)
    assert np.all(np.isfinite(matrix)), "non-finite row was not zero-filled"
    assert np.allclose(matrix[0], [1.0, 0.0, 0.0])
    assert np.all(matrix[1] == 0.0)
    # Only the finite vector reached the cache, under the owner key.
    assert [key for key, _ in cache.set_calls] == [
        embedding_cache_key(chunker.model_name, "alpha")
    ]
    for _key, payload in cache.set_calls:
        assert np.all(np.isfinite(np.asarray(payload["vector"])))


@pytest.mark.asyncio
async def test_reembed_single_rejects_non_finite_recovery() -> None:
    """round-9 pin: a non-finite vector from the recovery re-embed raises
    instead of being returned/cached."""
    chunker = _make_chunker(
        _StubEmbeddings([[float("nan"), float("nan"), float("nan")]]),
        _RecordingCacheManager(),
    )
    with pytest.raises(ValueError, match="비유한"):
        await chunker._reembed_single("alpha", 3)


# ---------------------------------------------------------------------------
# Cross-module parity (chunker ↔ chonkie adapter share the namespace)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_chunker_runtime_lookup_and_store_keys_agree() -> None:
    """P1 runtime parity: with quirky-whitespace input, the key the chunker
    looks up with and the key it stores with are identical AND equal to the
    owner's key. Pre-fix (f9792a8^) the store used the raw-text key, so
    this assertion failed — the miss was permanent and silent."""
    cache = _RecordingCacheManager()
    chunker = _make_chunker(_StubEmbeddings([[1.0, 2.0, 3.0]]), cache)

    await chunker._get_embeddings(["alpha   beta"])

    expected = embedding_cache_key(chunker.model_name, "alpha beta")
    assert cache.get_keys == [expected]
    assert [key for key, _ in cache.set_calls] == [expected]


def test_chonkie_adapter_key_delegates_to_owner() -> None:
    """The chonkie passthrough must derive the SAME key as the owner for
    the same (model, text) — it shares the on-disk namespace."""
    from core.chonkie_adapter import OllamaV2MoeEmbeddings

    fake_self = SimpleNamespace(model_name="mock-model")
    assert OllamaV2MoeEmbeddings._key(fake_self, "a  b") == embedding_cache_key(
        "mock-model", "a b"
    )


# ---------------------------------------------------------------------------
# Proofs against real past mistakes
# ---------------------------------------------------------------------------


def _git_show(rev: str, path: str) -> str:
    return subprocess.check_output(
        ["git", "show", f"{rev}:{path}"], cwd=_ROOT, text=True, encoding="utf-8"
    )


def _extract_static_method(
    rev: str, path: str, class_name: str, method_name: str
) -> Any:
    """AST-extract a static method from a real past revision and compile it."""
    tree = ast.parse(_git_show(rev, path))
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == method_name:
                    item.decorator_list = []
                    module = ast.fix_missing_locations(
                        ast.Module(body=[item], type_ignores=[])
                    )
                    namespace: dict[str, Any] = {"np": np, "Any": Any}
                    exec(compile(module, f"{rev}:{path}", "exec"), namespace)
                    return namespace[method_name]
    raise AssertionError(f"{class_name}.{method_name} not found in {rev}:{path}")


def _pre_fix_key(model: str, text: str) -> str:
    """Verbatim pre-P1 key shape from ``f9792a8^`` (historical reproduction,
    string-concatenated on purpose: this file must not look like a schema
    copy — the owner module is the only source)."""
    return "emb:" + model + ":" + xxhash.xxh64(text.encode()).hexdigest()


def test_round9_proof_pre_fix_source_accepted_non_finite() -> None:
    """The new finite check must fail on the real pre-fix source: at
    ``9d9b0b8^`` ``_as_valid_vector`` had no finite guard and served the
    NaN vector straight into the result matrix."""
    pre_fix = _extract_static_method(
        "9d9b0b8^",
        "src/core/semantic_chunker.py",
        "EmbeddingBasedSemanticChunker",
        "_as_valid_vector",
    )
    poisoned = pre_fix([float("nan"), 0.0, 0.0])
    assert poisoned is not None, "pre-fix shape unexpectedly rejected NaN"
    assert not np.all(np.isfinite(poisoned)), "pre-fix shape did not serve NaN"
    # The current owner-based guard rejects exactly that input.
    assert (
        EmbeddingBasedSemanticChunker._as_valid_vector([float("nan"), 0.0, 0.0]) is None
    )


def test_p1_proof_pre_fix_store_key_diverged_from_lookup() -> None:
    """At ``f9792a8^`` the lookup key normalized and the store key did not,
    so a whitespace-only difference produced a permanent miss. The owner
    makes the two forms identical by construction."""
    text = "alpha   beta"
    lookup_key = _pre_fix_key("m", " ".join(text.split()))  # normalized lookup
    store_key = _pre_fix_key("m", text)  # raw store key
    assert lookup_key != store_key, "pre-fix drift shape no longer reproduces"
    # The owner contract: the key of the raw text and the key of its
    # normalized form are identical, so lookup and store cannot diverge.
    assert embedding_cache_key("m", text) == embedding_cache_key(
        "m", normalize_embedding_text(text)
    )
