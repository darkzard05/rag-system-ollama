"""Single owner of the embedding cache entry schema (key + payload).

Two producers/consumers share the embedding cache namespace: the semantic
chunker's ``CacheManager`` path and the chonkie adapter's ``DiskCache``
passthrough (same on-disk directory). The ``emb:{model}:{xxh64}`` key
scheme, the whitespace normalization feeding it, and the
``{"vector": ..., "cache_version": ...}`` payload are a cross-module
contract: a schema change on one side silently misses (or misreads)
entries written by the other.

The class burned three times inside hand-copied versions of this schema:

- P1 (``f9792a8``): lookup keyed on normalized text while the store keyed
  on raw text — a whitespace difference alone caused a permanent miss.
- round-6 (``8d43a9a`` era): nameless embedders collapsed into one shared
  model bucket, so two distinct embedders served each other's cached
  vectors; the per-instance namespace fix lives in ``model_name`` callers.
- round-9 (``9d9b0b8``): non-finite embedder outputs were cached and later
  served, poisoning results and the cache.

Only this module decides the schema. Callers pass the model identity they
already extracted (``core.model_identity.model_identity``); this module
never derives identity itself. Gate:
``tests/unit/test_embedding_cache_schema_gate.py`` rejects hand-written
``emb:`` key f-strings and ``xxhash.xxh64`` calls outside this owner.
"""

from __future__ import annotations

from typing import Any

import xxhash

# Bump only together with readers that reject older payloads.
CACHE_VERSION = "1.0"


def normalize_embedding_text(text: str) -> str:
    """The only whitespace normalization feeding an embedding cache key.

    Lookup and store must normalize identically (the P1 fix): keying one
    side on raw text turns any whitespace difference into a permanent miss.
    """
    return " ".join(text.split())


def embedding_cache_key(model_name: str, text: str) -> str:
    """``emb:{model}:{xxh64(normalized text)}`` — the only key derivation.

    ``text`` may already be normalized; normalization is idempotent, so
    callers can pass raw or normalized text and still get the same key.
    """
    norm = normalize_embedding_text(text)
    return f"emb:{model_name}:{xxhash.xxh64(norm.encode()).hexdigest()}"


def embedding_cache_payload(vector: list[float]) -> dict[str, Any]:
    """The only embedding cache payload shape (writers only).

    Readers stay deliberately lenient (they accept a bare vector or a
    dict with ``vector`` and re-embed on anything unusable); only the
    write shape is fixed here.
    """
    return {"vector": vector, "cache_version": CACHE_VERSION}
