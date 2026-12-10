"""Keep cache/pool keys bound to the full identity of what they hold.

The same incomplete-key mistake recurred at four boundaries, each fixed where
it was noticed instead of at a shared derivation:

- the in-memory retriever pool keyed by ``file_hash`` alone served the
  previous embedder's vectors after an embedding-model swap (``44605ab``);
- query-cache reads/writes re-read the mutable session ``file_hash``, so a
  concurrent upload swapped the namespace mid-query (``5f456e2``);
- the payload-capped HF embedder wrapper exposed no model identity, so every
  HF model collapsed into one ``unknown`` vector-cache bucket (``751bad9``);
- the semantic fallback reranker was an unkeyed singleton that kept the first
  embedder forever (``f0aae60``, same commit as the document-copy fix).

Each boundary now has one shared derivation: ``retriever_pool_key`` /
``_embedder_identity`` for the pool, ``_config_file_hash`` for the query
cache, delegate ``model``/``model_name`` properties for embedder wrappers,
and an embedder-identity check for the fallback singleton. This gate fails
any call site that bypasses those derivations with a bare ``file_hash`` or a
session re-read.
"""

from __future__ import annotations

import ast
import pathlib
import textwrap

from core.resource_manager import ResourceCoordinator

_SRC_ROOT = pathlib.Path(__file__).resolve().parents[2] / "src"
_POOL_METHODS = {"get", "pin", "unpin", "put", "remove"}
_SURFACED_METHODS = {"get_retrievers", "register_retrievers", "unpin_retrievers"}


def _function_segment(source: str, name: str) -> str:
    """Return the source segment of the first function called ``name``."""
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
            node.name == name
        ):
            return ast.get_source_segment(source, node) or ""
    return ""


def _bare_pool_key_violations(source: str) -> list[str]:
    """Pool accesses keyed by a bare ``file_hash`` skip the embedder half."""
    tree = ast.parse(source)
    problems: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        func = node.func
        # ``<anything>.retrievers.<method>(file_hash, ...)`` — direct pool use.
        if (
            func.attr in _POOL_METHODS
            and isinstance(func.value, ast.Attribute)
            and func.value.attr == "retrievers"
            and node.args
            and ast.unparse(node.args[0]) == "file_hash"
        ):
            problems.append(f"line {getattr(node, 'lineno', '?')}: bare pool key")
            continue
        # Surfaced coordinator calls must name the embedder variant.
        if func.attr in _SURFACED_METHODS and not any(
            kw.arg == "embedder_key" for kw in node.keywords
        ):
            problems.append(
                f"line {getattr(node, 'lineno', '?')}: {func.attr} without embedder_key"
            )
    return problems


def _uses_pinned_hash_first(source: str) -> bool:
    return "_config_file_hash(config) or SessionManager.get(" in source


def _wrapper_delegates_identity(source: str) -> bool:
    body = _function_segment(source, "_PayloadCappedEmbeddings")
    if body:
        return "def model(self)" in body and "def model_name(self)" in body
    # Fall back to the class segment search: the class is not a function.
    # Check every class with that name: a TYPE_CHECKING-only stub may
    # precede the runtime class (now built lazily inside a factory).
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "_PayloadCappedEmbeddings":
            segment = ast.get_source_segment(source, node) or ""
            if "def model(self)" in segment and "def model_name(self)" in segment:
                return True
    return False


def _fallback_keyed_by_embedder(source: str) -> bool:
    body = _function_segment(source, "_get_semantic_fallback_reranker")
    return body.count("current.embedder is embedder") >= 2


def test_no_pool_access_uses_a_bare_file_hash_key() -> None:
    problems: list[str] = []
    for path in _SRC_ROOT.rglob("*.py"):
        rel = path.relative_to(_SRC_ROOT.parent)
        for problem in _bare_pool_key_violations(path.read_text(encoding="utf-8")):
            problems.append(f"{rel}: {problem}")
    assert not problems, (
        "Key retriever-pool access by retriever_pool_key(file_hash, "
        f"embedder_key) via the coordinator surfaced methods: {problems}"
    )


def test_retriever_pool_key_distinguishes_embedders() -> None:
    key = ResourceCoordinator.retriever_pool_key
    assert key("hash", "model-a") != key("hash", "model-b")
    assert key("hash", "model-a") != key("other", "model-a")
    assert key("hash") == "hash"


def test_pool_surfaces_share_the_pool_key_derivation() -> None:
    source = (_SRC_ROOT / "core/resource_manager.py").read_text(encoding="utf-8")
    for name in ("get_retrievers", "register_retrievers", "unpin_retrievers"):
        body = _function_segment(source, name)
        assert "retriever_pool_key(file_hash, embedder_key)" in body, (
            f"{name} must derive its pool key via retriever_pool_key (44605ab)"
        )


def test_prepare_and_build_share_one_embedder_identity() -> None:
    source = (_SRC_ROOT / "core/pipeline_builder.py").read_text(encoding="utf-8")
    # Lookup (prepare) and registration (build) must derive the same key.
    assert source.count("_embedder_identity(embedder)") >= 2, (
        "prepare and _build_impl must both call _embedder_identity(embedder), "
        "or the pool lookup and registration land on different keys (44605ab)"
    )


def test_query_cache_paths_prefer_the_pinned_config_hash() -> None:
    for rel in ("core/graph/_retrieval.py", "core/graph/_generate.py"):
        source = (_SRC_ROOT / rel).read_text(encoding="utf-8")
        assert _uses_pinned_hash_first(source), (
            f"{rel} must read _config_file_hash(config) before the mutable "
            "session file_hash for query-cache keys (5f456e2)"
        )


def test_embedder_wrappers_delegate_model_identity() -> None:
    source = (_SRC_ROOT / "core/_loaders.py").read_text(encoding="utf-8")
    assert _wrapper_delegates_identity(source), (
        "_PayloadCappedEmbeddings must delegate model/model_name to its "
        "delegate, or distinct HF models share one cache bucket (751bad9)"
    )


def test_fallback_reranker_singleton_is_keyed_by_embedder() -> None:
    source = (_SRC_ROOT / "core/async_reranker.py").read_text(encoding="utf-8")
    assert _fallback_keyed_by_embedder(source), (
        "_get_semantic_fallback_reranker must rebuild when the embedder "
        "identity changes (f0aae60)"
    )


def test_gate_rejects_the_pre_fix_implementations() -> None:
    """Each reconstructed past mistake must fail its matching check."""
    # Pre-44605ab pool access and surfaced call without the embedder key.
    old_pool = textwrap.dedent(
        """
        built = coordinator.retrievers.get(file_hash)
        result = await coordinator.get_retrievers(file_hash, None)
        """
    )
    assert len(_bare_pool_key_violations(old_pool)) == 2
    # Pre-5f456e2 query-cache namespace: session re-read only, no pinned hash.
    old_cache = 'file_hash = SessionManager.get("file_hash", session_id=sid)'
    assert not _uses_pinned_hash_first(old_cache)
    # Pre-751bad9 wrapper: delegate stored, identity never delegated.
    old_wrapper = textwrap.dedent(
        """
        class _PayloadCappedEmbeddings(Embeddings):
            def __init__(self, delegate):
                self._delegate = delegate
        """
    )
    assert not _wrapper_delegates_identity(old_wrapper)
    # Pre-f0aae60 fallback singleton: built once, embedder never rechecked.
    old_fallback = textwrap.dedent(
        """
        async def _get_semantic_fallback_reranker():
            global _semantic_fallback_reranker
            if _semantic_fallback_reranker is None:
                embedder = await ModelManager.get_embedder()
                _semantic_fallback_reranker = AsyncSemanticReranker(embedder)
            return _semantic_fallback_reranker
        """
    )
    assert not _fallback_keyed_by_embedder(old_fallback)
