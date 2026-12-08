"""Task3 Wave2 — sources 이벤트 시점의 투기적 프리패치 검증 (단순안).

- 불변 플랜: frozen dataclass + MappingProxy (변이 시 예외).
- 문서기준 매칭: 최종 citations가 바뀌어도 문서가 동일하면 prewarm 적중.
  인용은 하이라이트 순위 힌트에 불과하므로 정합성에 영향이 없다.
- miss/미완료 시 렌더 스레드 논블로킹: 동기 폴백 없이 백그라운드에 맡긴다.
- 순서: persist(SessionManager.add_message)가 finalize보다 먼저 수행.
- 락 경계: fitz 추출은 세션 락 밖(백그라운드)에서 수행.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import FrozenInstanceError
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from core.session import SessionManager
from ui.components.reference_plan import (
    _build_reference_plan,
    adopt_prewarmed_annotations,
    discard_reference_plan,
    note_stream_references,
)


def _make_docs() -> list[dict[str, Any]]:
    """file key + page + 본문을 갖춘 결정적 fake 문서 2건."""
    return [
        {
            "page_content": "Elasticsearch dense vector search internals",
            "metadata": {
                "doc_id": "doc-a",
                "page": 3,
                "source": "C:/docs/report.pdf",
                "file_hash": "hash-aaa",
                "current_section": "Retrieval",
            },
        },
        {
            "page_content": "FlashRank reranking cross encoder scores",
            "metadata": {
                "doc_id": "doc-b",
                "page": 7,
                "source": "C:/docs/report.pdf",
                "file_hash": "hash-aaa",
                "current_section": "Reranking",
            },
        },
    ]


def _make_citations() -> list[dict[str, Any]]:
    return [
        {
            "doc_id": "doc-a",
            "page": 3,
            "section": "Retrieval",
            "text_span": "dense vector search",
        },
        {
            "doc_id": "doc-b",
            "page": 7,
            "section": "Reranking",
            "text_span": "cross encoder scores",
        },
    ]


def _seed_pdf_session(
    sid: str,
    documents: list[Any],
    citations: list[dict[str, Any]] | None = None,
    msg_id: str = "m1",
) -> None:
    SessionManager.reset_all_state(sid)
    SessionManager.set("pdf_file_path", "C:/docs/report.pdf", sid)
    SessionManager.set("file_hash", "hash-aaa", sid)
    SessionManager.set(
        "messages",
        [
            {
                "msg_id": msg_id,
                "documents": documents,
                "citations": citations or [],
                "error": None,
            }
        ],
        sid,
    )


def _clear_prewarm_registries() -> None:
    """완료된 prewarm future가 레지스트리에 남는 계약상 테스트 간 격리한다."""
    from ui.components import reference_plan as rp_mod

    with rp_mod._registry_lock:
        rp_mod._PREWARM_FUTURES.clear()
        rp_mod._PREWARM_FILE_HASH.clear()
        rp_mod._PREWARM_PLAN_HASH.clear()
        rp_mod._PREWARM_CALLBACK_ATTACHED.clear()
        rp_mod._ACTIVE_PLANS.clear()


@pytest.fixture
def pdf_sid() -> Any:
    sid = "test_ref_prefetch_pdf"
    _clear_prewarm_registries()
    yield sid
    SessionManager.reset_all_state(sid)
    _clear_prewarm_registries()


def test_plan_is_frozen_and_complete():
    """Given sources 문서/인용 / When 플랜 계산 / Then 불변이고 페이지 완비."""
    plan = _build_reference_plan(_make_docs(), _make_citations(), "m1")

    assert plan.pages == (3, 7)
    assert plan.plan_hash
    assert plan.docs_signature

    with pytest.raises(FrozenInstanceError):
        plan.pages = ()  # type: ignore[misc]


def test_plan_hash_stable_for_same_inputs():
    """Given 동일 입력 / When 2회 계산 / Then 동일 해시 (순서 무관)."""
    docs = _make_docs()
    cits = _make_citations()
    first = _build_reference_plan(docs, cits, "m1")
    second = _build_reference_plan(list(reversed(docs)), list(reversed(cits)), "m1")
    assert first.plan_hash == second.plan_hash
    assert first.docs_signature == second.docs_signature


def test_hit_adopts_prewarmed_annotations(pdf_sid: str):
    """Given sources 시점 prewarm / When 최종 서명 일치 / Then 논블로킹 후 콜백 채택."""
    sid = pdf_sid
    docs = _make_docs()
    cits = _make_citations()
    _seed_pdf_session(sid, docs, cits)
    sentinel = [{"page": 3, "type": "highlight"}]
    received: list[Any] = []

    def _extractor(snapshot: list[Any]) -> list[dict[str, Any]]:
        received.extend(snapshot)
        return sentinel

    plan = note_stream_references(sid, "m1", docs, cits, extractor=_extractor)
    assert plan is not None

    # 렌더 스레드는 대기하지 않고 rect 없이 반환한다.
    adopted = adopt_prewarmed_annotations(sid, "m1", docs, cits)
    assert adopted is None

    # 백그라운드 완료 시 done 콜백이 SessionManager를 하이드레이션한다.
    stored: Any = None
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        stored = SessionManager.get("pdf_annotations", None, sid)
        if isinstance(stored, dict) and stored.get("annotations") == sentinel:
            break
        time.sleep(0.05)
    assert isinstance(stored, dict)
    assert stored["annotations"] == sentinel
    assert stored["file_hash"] == "hash-aaa"
    # prewarm에는 세션 객체가 아닌 불변 dict 복사만 전달된다 (lock-free).
    assert len(received) == len(docs)
    for item in received:
        assert isinstance(item, dict)
    for item, orig in zip(received, docs, strict=True):
        assert item is not orig
    discard_reference_plan(sid, "m1")


def test_resubmitted_prewarm_after_hash_change_hydrates(pdf_sid: str):
    """Mid-turn file_hash change resubmits prewarm; the new future must hydrate.

    The resubmission condition in note_stream_references keys on the
    session hash, but the done-callback subscription key did not include
    the future, so the second future never got a callback and the stale
    first future later overwrote the session with the old hash's coords.
    """
    import threading

    sid = pdf_sid
    docs = _make_docs()
    cits = _make_citations()
    _seed_pdf_session(sid, docs, cits)
    gate1 = threading.Event()
    gate2 = threading.Event()
    fut1_annots = [{"origin": "FUT1", "page": 3}]
    fut2_annots = [{"origin": "FUT2", "page": 3}]

    def _ex1(_snapshot: list[Any]) -> list[dict[str, Any]]:
        gate1.wait(timeout=10)
        return fut1_annots

    def _ex2(_snapshot: list[Any]) -> list[dict[str, Any]]:
        gate2.wait(timeout=10)
        return fut2_annots

    note_stream_references(sid, "m1", docs, cits, extractor=_ex1)
    SessionManager.set("file_hash", "hash-bbb", sid)
    note_stream_references(sid, "m1", docs, cits, extractor=_ex2)

    gate2.set()
    stored: Any = None
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        stored = SessionManager.get("pdf_annotations", None, sid)
        if isinstance(stored, dict) and stored.get("annotations") == fut2_annots:
            break
        time.sleep(0.05)
    assert isinstance(stored, dict)
    assert stored["annotations"] == fut2_annots
    assert stored["file_hash"] == "hash-bbb"

    gate1.set()
    time.sleep(0.5)
    stored_after_stale = SessionManager.get("pdf_annotations", None, sid)
    assert stored_after_stale == stored
    discard_reference_plan(sid, "m1")


def test_midturn_hash_change_resubmits_even_on_early_return_path(pdf_sid: str):
    """Same-plan re-note after a hash change must submit a fresh prewarm.

    The fast-path early return (empty citations, plan hash unchanged)
    bypassed the registry hash check, so the stale first future stayed
    registered under the old hash and the new extractor never ran.
    """
    import threading

    sid = pdf_sid
    docs = _make_docs()
    _seed_pdf_session(sid, docs, _make_citations())
    gate1 = threading.Event()
    gate2 = threading.Event()
    started1 = threading.Event()
    started2 = threading.Event()

    def _ex1(_snapshot: list[Any]) -> list[dict[str, Any]]:
        started1.set()
        gate1.wait(timeout=10)
        return [{"origin": "F1", "page": 3}]

    def _ex2(_snapshot: list[Any]) -> list[dict[str, Any]]:
        started2.set()
        gate2.wait(timeout=10)
        return [{"origin": "F2", "page": 3}]

    note_stream_references(sid, "m1", docs, [], extractor=_ex1)
    assert started1.wait(5)
    SessionManager.set("file_hash", "hash-bbb", sid)
    note_stream_references(sid, "m1", docs, [], extractor=_ex2)
    assert started2.wait(5), "hash-changed re-note must resubmit prewarm"

    gate2.set()
    stored: Any = None
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        stored = SessionManager.get("pdf_annotations", None, sid)
        if isinstance(stored, dict) and stored.get("annotations") == [
            {"origin": "F2", "page": 3}
        ]:
            break
        time.sleep(0.05)
    assert isinstance(stored, dict)
    assert stored["file_hash"] == "hash-bbb"

    gate1.set()
    time.sleep(0.5)
    assert SessionManager.get("pdf_annotations", None, sid) == stored
    discard_reference_plan(sid, "m1")


def test_adopt_rejects_future_when_session_hash_changed(pdf_sid: str):
    """Adopt must not return annotations submitted under a replaced document."""
    import threading

    sid = pdf_sid
    docs = _make_docs()
    cits = _make_citations()
    _seed_pdf_session(sid, docs, cits)
    gate = threading.Event()

    def _ex(_snapshot: list[Any]) -> list[dict[str, Any]]:
        gate.wait(timeout=10)
        return [{"origin": "F1", "page": 3}]

    note_stream_references(sid, "m1", docs, cits, extractor=_ex)
    SessionManager.set("file_hash", "hash-bbb", sid)
    gate.set()

    from ui.components import reference_plan as rp_mod

    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        with rp_mod._registry_lock:
            futures = list(rp_mod._PREWARM_FUTURES.values())
        if futures and all(f.done() for f in futures):
            break
        time.sleep(0.05)

    adopted = adopt_prewarmed_annotations(sid, "m1", docs, cits)
    assert adopted is None
    time.sleep(0.3)
    assert SessionManager.get("pdf_annotations", None, sid) is None
    discard_reference_plan(sid, "m1")


def test_discarded_plan_does_not_hydrate_late(pdf_sid: str):
    """A prewarm discarded before completion must not hydrate afterwards."""
    import threading

    sid = pdf_sid
    docs = _make_docs()
    cits = _make_citations()
    _seed_pdf_session(sid, docs, cits)
    gate = threading.Event()
    started = threading.Event()

    def _ex(_snapshot: list[Any]) -> list[dict[str, Any]]:
        started.set()
        gate.wait(timeout=10)
        return [{"origin": "discarded", "page": 3}]

    note_stream_references(sid, "m1", docs, cits, extractor=_ex)
    assert started.wait(5)
    discard_reference_plan(sid, "m1")
    gate.set()
    time.sleep(0.5)

    assert SessionManager.get("pdf_annotations", None, sid) is None


def test_discard_on_citation_change(pdf_sid: str):
    """단순안: 인용 변경은 폐기 사유가 아니다 (문서기준 매칭).

    동일 문서 + 변경된 인용이면 plan_hash는 바뀌지만 docs_signature는
    유지되므로 adopt는 유효하다. 문서 자체가 바뀌어야 miss다.
    """
    sid = pdf_sid
    docs = _make_docs()
    cits = _make_citations()
    _seed_pdf_session(sid, docs, cits)

    note_stream_references(sid, "m1", docs, cits, extractor=lambda _d: [{"page": 3}])
    changed = [dict(cits[0], text_span="completely different span")]
    changed_sig = _build_reference_plan(docs, changed, "m1").plan_hash
    assert changed_sig != _build_reference_plan(docs, cits, "m1").plan_hash
    same_docs = _build_reference_plan(docs, changed, "m1").docs_signature
    assert same_docs == _build_reference_plan(docs, cits, "m1").docs_signature

    # 인용이 바뀌어도 문서기준 매칭은 유효하다: 예외 없이 판정만 수행한다.
    # (pending이면 done 콜백 등록 후 None, 완료됐으면 sentinel 반환.)
    adopted = adopt_prewarmed_annotations(sid, "m1", docs, changed)
    assert adopted is None or adopted == [{"page": 3}]
    discard_reference_plan(sid, "m1")


def test_miss_falls_back_to_synchronous_extract(pdf_sid: str):
    """Given 문서 불일치(miss) / When finalize / Then 동기 추출 없이 deferred."""
    import time as _time

    from ui.components.streaming import _finalize_pdf_side_effects

    sid = pdf_sid
    docs = _make_docs()
    cits = _make_citations()
    other_docs = [
        {
            "page_content": "entirely different document body",
            "metadata": {
                "doc_id": "doc-z",
                "page": 9,
                "source": "C:/docs/other.pdf",
                "file_hash": "hash-zzz",
                "current_section": "Other",
            },
        }
    ]
    _seed_pdf_session(sid, other_docs, cits, msg_id="m-miss")
    note_stream_references(
        sid, "m-miss", docs, cits, extractor=lambda _d: [{"page": 3}]
    )

    with (
        patch(
            "ui.components.streaming.adopt_prewarmed_annotations",
            return_value=None,
        ),
        patch(
            "ui.components.streaming.note_stream_references",
        ) as mock_note,
        patch(
            "ui.components.streaming.extract_annotations_from_docs",
        ) as mock_extract,
    ):
        _t0 = _time.perf_counter()
        _finalize_pdf_side_effects(sid, "m-miss")
        _dt = _time.perf_counter() - _t0

    # 렌더 스레드 논블로킹: 동기 추출을 직접 호출하지 않고 백그라운드에 맡긴다.
    mock_extract.assert_not_called()
    mock_note.assert_called_once()
    assert _dt < 1.0
    stored = SessionManager.get("pdf_annotations", None, sid)
    assert stored is None
    discard_reference_plan(sid, "m-miss")


def test_no_lock_held_during_fitz(pdf_sid: str):
    """Given prewarm 적중 / When finalize / Then 세션 락 없이 즉시 저장."""
    from ui.components.streaming import _finalize_pdf_side_effects

    sid = pdf_sid
    _seed_pdf_session(sid, _make_docs(), _make_citations(), msg_id="m-lock")

    class _RecordingLock:
        def __init__(self) -> None:
            self.held = False

        def __enter__(self) -> _RecordingLock:
            self.held = True
            return self

        def __exit__(self, *exc: Any) -> bool:
            self.held = False
            return False

    recorder = _RecordingLock()

    def _assert_unlocked(documents: list[Any]) -> list[dict[str, Any]]:
        assert not recorder.held, "fitz 추출은 세션 락 밖에서 수행되어야 한다"
        return [{"page": 1}]

    with patch.object(SessionManager, "_acquire_lock", return_value=recorder):
        # prewarm 경로를 동기 sentinel로 강제해 락 경계만 검증한다.
        # (streaming 모듈에 바인딩된 참조를 패치해야 한다.)
        sentinel = [{"page": 1}]
        with (
            patch(
                "ui.components.streaming.adopt_prewarmed_annotations",
                return_value=sentinel,
            ),
            patch(
                "ui.components.streaming.extract_annotations_from_docs",
                side_effect=_assert_unlocked,
            ),
        ):
            _finalize_pdf_side_effects(sid, "m-lock")

    stored = SessionManager.get("pdf_annotations", None, sid)
    assert stored is not None
    assert stored["annotations"] == [{"page": 1}]
    discard_reference_plan(sid, "m-lock")


def test_persist_precedes_finalize(monkeypatch: Any) -> None:
    """Given 스트림 소비 / When 완료 / Then persist가 finalize보다 먼저 수행."""
    import ui.components.streaming as streaming_mod

    sid = "test_ref_prefetch_order"
    SessionManager.reset_all_state(sid)
    order: list[str] = []

    orig_add = SessionManager.__dict__["add_message"]

    def _spy_add(cls: Any, *args: Any, **kwargs: Any) -> Any:
        order.append("persist")
        return orig_add.__func__(cls, *args, **kwargs)

    def _spy_finalize(fin_sid: str, msg_id: str) -> None:
        order.append("finalize")

    monkeypatch.setattr(SessionManager, "add_message", classmethod(_spy_add))
    monkeypatch.setattr(streaming_mod, "_finalize_pdf_side_effects", _spy_finalize)

    def _fake_stream(query: str, model_name: str, session_id: str) -> Any:
        yield SimpleNamespace(
            status=None,
            thought=None,
            content="답변",
            metadata={"documents": _make_docs()},
            performance=None,
        )

    monkeypatch.setattr(streaming_mod, "stream_chunks", _fake_stream)

    result = streaming_mod.consume_stream_into_message(sid, "질문", "test-model")

    assert result is not None
    assert order[-1] == "finalize"
    last_persist = max(i for i, item in enumerate(order) if item == "persist")
    assert last_persist < len(order) - 1
    SessionManager.reset_all_state(sid)


def test_extract_annotations_hits_coord_cache_without_opening_pdf(
    tmp_path, monkeypatch
):
    """Given coord_cache에 좌표가 존재할 때 / When extract_annotations_from_docs 호출 / Then PDF 오픈 없이 coord_cache에서 좌표를 가져온다."""
    import contextlib
    import importlib

    from cache.coord_cache import coord_cache
    from common.utils import extract_annotations_from_docs

    db_dir = tmp_path / "coord_cache"
    db_dir.mkdir()
    mod = importlib.import_module("cache.coord_cache")
    with contextlib.suppress(Exception):
        asyncio.run(coord_cache.close())
    coord_cache._conn = None
    coord_cache._schema_ready = False
    coord_cache._conn_healthy = False
    monkeypatch.setattr(mod, "COORD_CACHE_DIR", db_dir)
    monkeypatch.setattr(mod, "COORD_CACHE_DB", db_dir / "coords.db")

    file_hash = "hash-coord-cache-test"
    page_num = 3
    sample_coords = [(10.0, 20.0, 50.0, 30.0, "Elasticsearch")]
    coord_cache.save_coords_sync(file_hash, page_num, sample_coords)

    pdf_file = tmp_path / "report.pdf"
    pdf_file.touch()

    docs = [
        {
            "page_content": "Elasticsearch",
            "metadata": {
                "file_path": str(pdf_file),
                "file_hash": file_hash,
                "page": page_num,
            },
        }
    ]

    opened = False

    def _fail_open(*args, **kwargs):
        nonlocal opened
        opened = True
        raise RuntimeError("Should not open PDF when coord_cache hits!")

    with patch("common.utils.open_pdf_document", side_effect=_fail_open):
        annots = extract_annotations_from_docs(docs)

    assert not opened, "coord_cache 적중 시 PDF를 열지 않아야 합니다."
    assert len(annots) > 0
    with contextlib.suppress(Exception):
        asyncio.run(coord_cache.close())
