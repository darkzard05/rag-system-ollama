"""Keep every pipeline phase boundary honoring cancellation.

A cancel landing mid-build was honored only where that phase's author
remembered to check: before chunking (``00af3b5``), after the vector-cache
load on the hit path (``d7e9fd6``), and while ``register_retrievers`` +
``build_graph`` compiled inside register (``9f80bcb``). Each missed boundary
still committed the engine and reported success after the user cancelled.

``_build_impl`` now checkpoints with ``_check()`` after each expensive phase
(cache load, chunking/indexing, register) and threads
``check_cancelled``/``cancel`` into ``_register_and_finalize``, which
rechecks before ``set_engine`` commits. This gate pins those checkpoints so
the next added phase cannot silently skip its own.
"""

from __future__ import annotations

import ast
import pathlib
import textwrap

_SRC_ROOT = pathlib.Path(__file__).resolve().parents[2] / "src"
_BUILDER = "core/pipeline_builder.py"


def _function_segment(source: str, name: str) -> str:
    """Return the source segment of the first function called ``name``."""
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
            node.name == name
        ):
            return ast.get_source_segment(source, node) or ""
    return ""


def _check_between(body: str, start_token: str, end_token: str) -> bool:
    """True when a ``_check()`` checkpoint sits between two phase tokens."""
    start = body.find(start_token)
    if start < 0:
        return False
    end = body.find(end_token, start)
    if end < 0:
        return False
    check_at = body.find("_check()", start)
    return 0 <= check_at < end


def _register_checks_cancel_before_commit(source: str) -> bool:
    body = _function_segment(source, "_register_and_finalize")
    gather_at = body.find("await asyncio.gather(")
    commit_at = body.find("EngineCacheManager.set_engine(")
    if not (0 <= gather_at < commit_at):
        return False
    window = body[gather_at:commit_at]
    return "cancel.is_set()" in window and "check_cancelled()" in window


def _register_calls_thread_cancel(source: str) -> bool:
    body = _function_segment(source, "_build_impl")
    return (
        body.count("check_cancelled=check_cancelled") >= 2
        and body.count("cancel=cancel") >= 2
    )


def _build_impl_checkpoints_cancel(source: str) -> bool:
    body = _function_segment(source, "_build_impl")
    return all(
        (
            # d7e9fd6: a cancel during the disk cache load is honored before
            # the hit path registers anything.
            _check_between(body, "cache.load", "await self._register_and_finalize("),
            # A cancel landing during the tokenizer warmup await (a cold load
            # can take tens of seconds) must stop before chunking starts.
            _check_between(body, "await _tokenizer_warmup", "await split_documents("),
            # 00af3b5: a cancel during chunking/indexing stops before the
            # fresh register.
            _check_between(
                body,
                "await split_documents(",
                "vector_store, bm25_retriever = await asyncio.gather(",
            ),
            # 9f80bcb: a cancel during register's post-commit work is not
            # reported as success (no cache save afterwards).
            _check_between(
                body, "_t_register_ms = (time.perf_counter() - _t0)", "cache.save"
            ),
        )
    )


def test_register_rechecks_cancel_before_committing_the_engine() -> None:
    source = (_SRC_ROOT / _BUILDER).read_text(encoding="utf-8")
    assert _register_checks_cancel_before_commit(source), (
        "_register_and_finalize must recheck cancel/check_cancelled after the "
        "register+build_graph gather and before set_engine (9f80bcb)"
    )


def test_both_register_calls_thread_the_cancel_inputs() -> None:
    source = (_SRC_ROOT / _BUILDER).read_text(encoding="utf-8")
    assert _register_calls_thread_cancel(source), (
        "both _register_and_finalize call sites (cache-hit and fresh) must "
        "pass check_cancelled=check_cancelled and cancel=cancel (9f80bcb)"
    )


def test_build_impl_checkpoints_after_each_expensive_phase() -> None:
    source = (_SRC_ROOT / _BUILDER).read_text(encoding="utf-8")
    assert _build_impl_checkpoints_cancel(source), (
        "_build_impl must _check() after the cache load, after chunking, "
        "and after register before saving the cache (00af3b5/d7e9fd6/9f80bcb)"
    )


def test_gate_rejects_the_pre_fix_boundaries() -> None:
    """Each reconstructed past boundary must fail its matching check."""
    # Pre-9f80bcb register: gather, then straight to set_engine.
    old_register = textwrap.dedent(
        """
        async def _register_and_finalize(self, file_hash, vector_store, bm25):
            _, workflow = await asyncio.gather(
                register_retrievers(file_hash, vector_store, bm25),
                build_graph(),
            )
            EngineCacheManager.set_engine(self.session_id, workflow, file_hash)
        """
    )
    assert not _register_checks_cancel_before_commit(old_register)
    # Pre-d7e9fd6 cache-hit path: load, then register with no checkpoint.
    old_build = textwrap.dedent(
        """
        async def _build_impl(self, embedder, file_hash):
            cache_data = await asyncio.to_thread(cache.load, embedder)
            if cache_data:
                await self._register_and_finalize(file_hash, vs, bm25)
        """
    )
    assert not _build_impl_checkpoints_cancel(old_build)
    # Pre-9f80bcb call sites: cancel inputs not threaded at all.
    assert not _register_calls_thread_cancel(old_build)
