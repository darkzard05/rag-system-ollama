"""Adopting a prewarmed plan must not rebuild the whole reference plan."""

from __future__ import annotations

from concurrent.futures import Future
from typing import Any
from unittest.mock import patch

from ui.components import reference_plan as rp_mod


def _docs(text: str) -> list[Any]:
    return [{"page_content": text, "metadata": {"page": 1}}]


def _seed(
    sid: str, msg_id: str, docs: list[Any]
) -> tuple[Any, Future[list[dict[str, Any]]]]:
    plan = rp_mod._build_reference_plan(docs, [], msg_id)
    fut: Future[list[dict[str, Any]]] = Future()
    with rp_mod._registry_lock:
        rp_mod._ACTIVE_PLANS[(sid, msg_id)] = plan
        rp_mod._PREWARM_FUTURES[plan.docs_signature] = fut
    return plan, fut


def _cleanup(
    sid: str, msg_id: str, sig: str, fut: Future[list[dict[str, Any]]]
) -> None:
    with rp_mod._registry_lock:
        rp_mod._ACTIVE_PLANS.pop((sid, msg_id), None)
        rp_mod._PREWARM_FUTURES.pop(sig, None)
    if not fut.done():
        fut.cancel()


def test_adopt_uses_active_signature_without_rebuilding_plan() -> None:
    sid, msg_id = "adopt-no-rebuild", "m1"
    docs = _docs("retrieval augmented generation")
    plan, fut = _seed(sid, msg_id, docs)
    try:
        with patch.object(
            rp_mod, "_build_reference_plan", side_effect=AssertionError("plan rebuilt")
        ):
            got = rp_mod.adopt_prewarmed_annotations(sid, msg_id, docs, [])
        assert got is None
    finally:
        _cleanup(sid, msg_id, plan.docs_signature, fut)


def test_adopt_mismatch_rejects_without_rebuilding_plan() -> None:
    sid, msg_id = "adopt-no-rebuild-mismatch", "m2"
    docs = _docs("retrieval augmented generation")
    plan, fut = _seed(sid, msg_id, docs)
    changed = _docs("a completely different document body")
    try:
        with patch.object(
            rp_mod, "_build_reference_plan", side_effect=AssertionError("plan rebuilt")
        ):
            got = rp_mod.adopt_prewarmed_annotations(sid, msg_id, changed, [])
        assert got is None
    finally:
        _cleanup(sid, msg_id, plan.docs_signature, fut)
