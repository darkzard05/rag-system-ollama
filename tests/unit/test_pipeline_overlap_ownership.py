"""Overlapping same-session builds must not clobber the sibling build.

Behavior under test through PipelineBuilder.build (with _build_impl
stubbed only to schedule the interleaving): when build A and build B
for the same session overlap, the earlier build owns the session only
until the later one starts. A's failure rollback must not erase B's
in-flight publish, and A's late success must not commit over B.
"""

import asyncio

import pytest

import core.pipeline_builder as pb
from core.session import SessionManager

SID = "overlap_owner_sid"


def _seed_prior_success() -> None:
    SessionManager.reset()
    SessionManager.init_session(SID)
    SessionManager.set("file_hash", "hashP0", session_id=SID)
    SessionManager.set("pdf_file_path", "/docs/p0.pdf", session_id=SID)
    SessionManager.set("last_uploaded_file_name", "p0.pdf", session_id=SID)


def _install_stub(monkeypatch, outcomes):
    """outcomes: list of ('fail'|'ok') per build call, in start order."""
    started = [asyncio.Event() for _ in outcomes]
    release = [asyncio.Event() for _ in outcomes]
    calls = {"n": 0}

    async def fake_build_impl(self, file_path, file_name, embedder, file_hash, *args):
        idx = calls["n"]
        calls["n"] += 1
        started[idx].set()
        await release[idx].wait()
        if outcomes[idx] == "fail":
            raise RuntimeError(f"build {idx} failed")
        return (f"'{file_name}' done", False)

    monkeypatch.setattr(pb.PipelineBuilder, "_build_impl", fake_build_impl)
    return started, release


async def test_failed_older_build_does_not_clobber_inflight_sibling(monkeypatch):
    _seed_prior_success()
    started, release = _install_stub(monkeypatch, ["fail", "ok"])
    builder = pb.PipelineBuilder(SID)

    task_a = asyncio.create_task(
        builder.build("/docs/x.pdf", "x.pdf", object(), file_hash="hashX")
    )
    await started[0].wait()
    task_b = asyncio.create_task(
        builder.build("/docs/x.pdf", "x.pdf", object(), file_hash="hashX")
    )
    await started[1].wait()

    release[0].set()
    with pytest.raises(RuntimeError):
        await task_a
    # B still owns the session publish for hashX.
    assert SessionManager.get("file_hash", session_id=SID) == "hashX"

    release[1].set()
    result_b = await task_b
    assert result_b[1] is False
    assert SessionManager.get("file_hash", session_id=SID) == "hashX"
    committed = SessionManager.get(pb._COMMITTED_FILE_KEY, session_id=SID)
    assert committed is not None
    assert committed.file_hash == "hashX"


async def test_succeeding_older_build_does_not_commit_over_sibling(monkeypatch):
    _seed_prior_success()
    started, release = _install_stub(monkeypatch, ["ok", "fail"])
    builder = pb.PipelineBuilder(SID)

    task_a = asyncio.create_task(
        builder.build("/docs/x.pdf", "x.pdf", object(), file_hash="hashX")
    )
    await started[0].wait()
    task_b = asyncio.create_task(
        builder.build("/docs/x.pdf", "x.pdf", object(), file_hash="hashX")
    )
    await started[1].wait()

    release[0].set()
    await task_a
    committed = SessionManager.get(pb._COMMITTED_FILE_KEY, session_id=SID)
    assert committed is not None
    assert committed.file_hash == "hashP0"

    release[1].set()
    with pytest.raises(RuntimeError):
        await task_b
    # The owning (newer) build failed: rollback to the prior success.
    assert SessionManager.get("file_hash", session_id=SID) == "hashP0"
    committed = SessionManager.get(pb._COMMITTED_FILE_KEY, session_id=SID)
    assert committed is not None
    assert committed.file_hash == "hashP0"
