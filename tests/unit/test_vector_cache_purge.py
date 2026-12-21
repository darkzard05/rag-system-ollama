"""purge_vector_cache: per-document disk cache removal (reindex action).

The reindex button purges every cache directory owned by one file_hash
before requesting a rebuild, so the next build misses the disk cache and
re-indexes from the stored PDF. These tests pin the prefix semantics
(all embedder variants + staging dirs go, sibling documents survive),
the in-memory object-cache drop, and the hash validation boundary.
"""

from __future__ import annotations

import os
from unittest.mock import patch

import pytest

from cache.vector_cache import purge_vector_cache


def _make_cache_dir(base: str, name: str) -> str:
    path = os.path.join(base, name)
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, "doc_splits.json"), "w", encoding="utf-8") as fh:
        fh.write("{}")
    return path


def test_purge_removes_all_variants_and_staging_but_keeps_siblings(tmp_path):
    base = str(tmp_path)
    variant_a = _make_cache_dir(base, "h1_embA")
    variant_b = _make_cache_dir(base, "h1_embB")
    staging = _make_cache_dir(base, "h1_embA.tmp.abc12345")
    sibling = _make_cache_dir(base, "h2_embA")

    with patch("cache.vector_cache._shared_vector_object_cache") as bridge:
        removed = purge_vector_cache("h1", cache_dir=base)

    assert sorted(removed) == sorted([variant_a, variant_b, staging])
    assert not os.path.exists(variant_a)
    assert not os.path.exists(variant_b)
    assert not os.path.exists(staging)
    assert os.path.exists(sibling)
    # Every removed directory must also leave the in-memory object cache.
    assert bridge.delete_sync.call_count == 3


def test_purge_requires_exact_hash_underscore_boundary(tmp_path):
    base = str(tmp_path)
    # "h1x_emb" shares the "h1" text but not the "{hash}_" directory boundary.
    keep = _make_cache_dir(base, "h1x_emb")
    with patch("cache.vector_cache._shared_vector_object_cache"):
        removed = purge_vector_cache("h1", cache_dir=base)
    assert removed == []
    assert os.path.exists(keep)


def test_purge_missing_base_is_noop(tmp_path):
    base = os.path.join(str(tmp_path), "does-not-exist")
    with patch("cache.vector_cache._shared_vector_object_cache"):
        assert purge_vector_cache("h1", cache_dir=base) == []


def test_purge_rejects_invalid_hash(tmp_path):
    with pytest.raises(ValueError, match="invalid file_hash"):
        purge_vector_cache("../escape", cache_dir=str(tmp_path))
