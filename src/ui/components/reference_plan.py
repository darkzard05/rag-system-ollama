"""투기적 참조 프리패치: 불변 레퍼런스 플랜 + 주석 prewarm.

``sources`` 이벤트 시점에 ``_build_reference_plan`` 으로 불변 플랜을 1회
계산하고, ``extract_annotations_from_docs`` 의 fitz 작업을 ``AsyncWorker``
백그라운드 루프(``asyncio.to_thread``)에 선행 제출한다. 최종 확정 시점
(``_finalize_pdf_side_effects``)에는 문서 서명 기준으로 적중(hit)을 판정해
채택하고, 불일치(miss)/미완료이면 동기 폴백 없이 백그라운드 완료에 맡긴다
(렌더 스레드 논블로킹). 스냅샷은 인용의 ``text_span`` 도 담으므로 같은 문서라도
인용이 바뀌면 추출을 다시 제출한다. 영속화(persist) → 하이드레이션(hydrate) →
동기화(sync) 순서는 절대 바꾸지 않는다.

좌표 불변식: 루프 격리(백그라운드는 ``SessionManager`` 락을 잡지 않음),
write-behind no-drop(adopt 실패 시 동기 폴백이 항상 주석을 보장),
hydration-before-read(``pdf_annotations`` set은 확정 이후에만 수행).
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from collections.abc import Callable
from concurrent.futures import CancelledError as FuturesCancelledError
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeoutError
from dataclasses import dataclass
from typing import Any

from common.utils import doc_stable_id, fast_hash
from ui.components.chat_references import ordered_reference_view
from ui.components.common import (
    coerce_page,
    get_doc_metadata,
    normalize_text_for_dedup,
)

logger = logging.getLogger(__name__)

__all__ = [
    "ReferencePlan",
    "_build_reference_plan",
    "adopt_prewarmed_annotations",
    "discard_reference_plan",
    "note_stream_references",
]

#: prewarm future 대기 상한(초). 초과 시 동기 폴백한다.
PREWARM_WAIT_S = 10.0

#: 레지스트리 상한 (턴 종료 후 정리되지만 방어용으로 유지).
_MAX_ACTIVE_PLANS = 64
_MAX_PREWARM_FUTURES = 16
#: Session-sequence bound: one int per session that ever submitted would
#: otherwise grow without limit on a long-lived server.
_MAX_SESSION_SEQS = 512


@dataclass(frozen=True, slots=True)
class ReferencePlan:
    """sources 이벤트 시점에 1회 계산되는 불변 레퍼런스 플랜.

    ``plan_hash`` 는 documents 서명과 citations 서명을 함께 묶으며,
    최종 확정 시점의 서명과 비교해 hit/miss를 판정한다. 페이지/섹션/발췌
    매핑은 렌더러가 ``ordered_reference_view`` 를 직접 재계산하므로 플랜에
    복제하지 않는다.
    """

    plan_hash: str
    docs_signature: str
    pages: tuple[int, ...]


_ACTIVE_PLANS: dict[tuple[str, str], ReferencePlan] = {}
_PREWARM_FUTURES: dict[str, Future[list[dict[str, Any]]]] = {}
#: prewarm 제출 시점의 문서 해시. 완료 콜백이 새 문서의 해시를 읽지 않도록 보관.
_PREWARM_FILE_HASH: dict[str, str | None] = {}
#: 문서 서명별 마지막 제출 플랜. 스냅샷은 인용의 text_span도 포함하므로
#: 인용이 바뀌면 같은 문서라도 새 추출을 제출해야 한다.
_PREWARM_PLAN_HASH: dict[str, str] = {}
#: 턴별 제출 시점 file_hash. 문서 서명만으로는 세션 해시가 다른 두 세션이
#: 같은 서명을 공유할 수 있어(문서에 file_hash가 없으면 source로 대체),
#: 재사용/채택은 제출 세션의 해시가 일치할 때만 허용한다.
_PREWARM_TURN_HASH: dict[tuple[str, str], str | None] = {}
#: 턴별 제출 시점 pdf_file_path. 제출 해시가 없을 때(finalize 스탬프) 같은
#: 문서인지의 유일한 판별자다 (round-3 interrogate pin).
_PREWARM_TURN_PDF_PATH: dict[tuple[str, str], str | None] = {}
#: 턴별 제출 시점 세대. finalize 재제출이 원래 스트림의 세대에 묶이게 해
#: 리셋 후 낡은 턴의 재제출이 새 세대로 하이드레이션하지 못하게 한다
#: (round-6 interrogate pin).
_PREWARM_TURN_GEN: dict[tuple[str, str], int] = {}
#: 턴별 최신 prewarm future identity. 재제출(세션 해시 변경 등)이 같은 턴의
#: future를 교체하면, 뒤늦게 끝나는 옛 future는 이 기록과 어긋나므로 버린다.
#: future 객체 자체를 저장한다 — id(fut) 정수는 CPython 주소 재사용으로 죽은
#: future의 등록을 새 future가 물려받게 한다 (41efa65과 동일 계열, tombstone
#: 센티널 -1/-2는 int로 유지).
_PREWARM_TURN_FUTURE: dict[tuple[str, str], Future[Any] | int] = {}
#: 턴별 제출 순번과 세션별 최신 순번. 새 턴이 제출된 뒤 늦게 완료되는 이전
#: 턴의 future는 세션 최신 순번과 어긋나므로 pdf_annotations를 덮어쓰지 못한다
#: (per-turn 검사는 같은 턴 안의 재제출만 막을 수 있었다).
_PREWARM_TURN_SEQ: dict[tuple[str, str], int] = {}
_PREWARM_SESSION_SEQ: dict[str, int] = {}
#: Session-level reset seal (round-14 pin): the session generation observed
#: at discard_prewarm_session time. Per-turn tombstones can be evicted
#: before the discard runs, so a stale re-note that must recapture its
#: generation (turn_generation=None) is refused while it carries no
#: post-reset TURN_GEN stamp instead of rebinding to the fresh generation.
_PREWARM_SESSION_RESET_GEN: dict[str, int] = {}
_PREWARM_SUBMIT_SEQ = 0
_registry_lock = threading.Lock()

#: done 콜백 등록 여부. future는 문서 서명별로 공유되지만 각 턴과 각 플랜은
#: 자신만의 콜백을 필요로 한다. (docs_signature, plan_hash, sid, msg_id, fut).
#: future 객체 자체를 키로 둔다. id(fut)를 쓰면 CPython 주소 재사용 시
#: 새 future가 죽은 future의 콜백 등록을 물려받을 수 있다.
_PREWARM_CALLBACK_ATTACHED: set[tuple[str, str, str, str, Future[Any]]] = set()


# Shared single source (ui.components.common); alias keeps call sites local.
_normalize_text = normalize_text_for_dedup


def _doc_page(doc: Any) -> int:
    """문서 메타데이터의 페이지 번호 (실패 시 1)."""
    return coerce_page(get_doc_metadata(doc).get("page")) or 1


def _doc_file_key(doc: Any) -> str:
    """memo 키 호환용 파일 식별자 (file_hash 우선, 없으면 경로)."""
    meta = get_doc_metadata(doc)
    file_hash = meta.get("file_hash")
    if file_hash:
        return str(file_hash)
    return str(meta.get("file_path") or meta.get("source") or "")


def _doc_content(doc: Any) -> str:
    """Document 객체/dict 양식을 모두 지원하는 본문 추출."""
    content = getattr(doc, "page_content", None)
    if content is None and isinstance(doc, dict):
        content = doc.get("page_content")
    return content if isinstance(content, str) else ""


# [최적화] 문서 시그니처 계산 캐시 (단일 프로세스 내 중복 해싱 방지).
# 키는 리스트 identity가 아니라 내용이다. CPython은 해제된 리스트의 주소를
# 재사용하므로 id() 기반 키는 다른 문서 집합에 이전 서명을 돌려준다.
_DOCS_SIG_CACHE: dict[tuple[tuple[str, str, str, str], ...], str] = {}


def _docs_signature(documents: list[Any]) -> str:
    """문서 집합 서명: file key + page + 정규 본문 해시 (순서 무관)."""
    if not documents:
        return fast_hash("[]")

    cache_key = tuple(
        (
            doc_stable_id(doc),
            _doc_file_key(doc),
            str(_doc_page(doc)),
            _doc_content(doc),
        )
        for doc in documents
    )
    cached = _DOCS_SIG_CACHE.get(cache_key)
    if cached is not None:
        return cached

    parts: list[str] = []
    for doc in documents:
        norm = _normalize_text(_doc_content(doc))
        parts.append(
            "|".join(
                [
                    doc_stable_id(doc),
                    _doc_file_key(doc),
                    str(_doc_page(doc)),
                    fast_hash(norm),
                ]
            )
        )
    sig = fast_hash(json.dumps(sorted(parts), sort_keys=True))
    if len(_DOCS_SIG_CACHE) > 128:
        _DOCS_SIG_CACHE.clear()
    _DOCS_SIG_CACHE[cache_key] = sig
    return sig


def _citations_signature(citations: list[dict[str, Any]]) -> str:
    """인용 집합 서명: doc_id + page + section + span 해시 (순서 무관)."""
    parts: list[str] = []
    for cit in citations or []:
        if not isinstance(cit, dict) or cit.get("doc_id") is None:
            continue
        parts.append(
            "|".join(
                [
                    str(cit.get("doc_id")),
                    str(cit.get("page") or ""),
                    str(cit.get("section") or ""),
                    fast_hash(_normalize_text(cit.get("text_span"))),
                ]
            )
        )
    return fast_hash(json.dumps(sorted(parts), sort_keys=True))


def _expected_plan_hash(docs_signature: str, citations: list[dict[str, Any]]) -> str:
    """플랜 해시 재계산: 문서와 인용 서명이 모두 같을 때만 기존 플랜과 일치한다."""
    return fast_hash(
        json.dumps(
            {"docs": docs_signature, "cits": _citations_signature(citations)},
            sort_keys=True,
        )
    )


def _build_reference_plan(
    documents: list[Any],
    citations: list[dict[str, Any]],
    msg_id: str = "",
) -> ReferencePlan:
    """불변 레퍼런스 플랜을 계산한다 (순수 함수, 락 없음).

    ``chat_references.ordered_reference_view`` 를 단일 진원으로 사용해
    그룹화(페이지 기준 1버튼, Branch-D 텍스트 dedup, 구체적 섹션명 보존)를
    공유한다. 플랜은 해시 판정에 필요한 서명과 페이지 목록만 보유하고,
    렌더러는 매핑을 직접 재계산한다. Streamlit 호출 없음 — 렌더는
    호출자가 담당한다.
    """
    docs = list(documents or [])
    cits = [c for c in (citations or []) if isinstance(c, dict)]

    entries, _page_to_excerpt = ordered_reference_view(docs, cits)

    docs_sig = _docs_signature(docs)
    plan_hash = _expected_plan_hash(docs_sig, cits)
    return ReferencePlan(
        plan_hash=plan_hash,
        docs_signature=docs_sig,
        pages=tuple(entry["page"] for entry in entries),
    )


def _snapshot_documents(
    documents: list[Any], citations: list[dict[str, Any]] | None = None
) -> list[dict[str, Any]]:
    """prewarm용 불변 스냅샷: 세션 객체와 공유하지 않는 순수 dict 복사.

    ``extract_annotations_from_docs`` 는 dict 양식(``page_content`` /
    ``metadata``)을 지원하므로, 원본 Document 객체를 백그라운드 스레드와
    공유하지 않고 값만 복사해 락-프리로 전달한다. 인용의 ``text_span`` 을
    ``grounded_span`` 으로 함께 실어 보내 발췌와 하이라이트가 같은 문장을
    가리키게 한다.
    """
    spans: dict[str, str] = {}
    for cit in citations or []:
        if not isinstance(cit, dict):
            continue
        doc_id = cit.get("doc_id")
        span = cit.get("text_span")
        if doc_id is not None and isinstance(span, str) and span.strip():
            spans.setdefault(str(doc_id), span.strip())

    snapshot: list[dict[str, Any]] = []
    for doc in documents or []:
        meta = dict(get_doc_metadata(doc))
        grounded = spans.get(doc_stable_id(doc))
        if grounded:
            meta["grounded_span"] = grounded
        snapshot.append({"page_content": _doc_content(doc), "metadata": meta})
    return snapshot


def _evict_if_needed_locked() -> None:
    """레지스트리 상한 방어 (호출자는 ``_registry_lock`` 보유)."""
    while len(_ACTIVE_PLANS) > _MAX_ACTIVE_PLANS:
        _ACTIVE_PLANS.pop(next(iter(_ACTIVE_PLANS)))
    while len(_PREWARM_FUTURES) > _MAX_PREWARM_FUTURES:
        # Never evict a signature with an attached (pending) callback
        # (round-9 interrogate pin): discarding its subscription orphans
        # the pending completion's cross-turn guard.
        _pending_sigs = {key[0] for key in _PREWARM_CALLBACK_ATTACHED}
        _evictable_sigs = [s for s in _PREWARM_FUTURES if s not in _pending_sigs]
        if not _evictable_sigs:
            break
        evicted_signature = _evictable_sigs[0]
        del _PREWARM_FUTURES[evicted_signature]
        _PREWARM_FILE_HASH.pop(evicted_signature, None)
        _PREWARM_PLAN_HASH.pop(evicted_signature, None)
        _discard_subscriptions_locked(evicted_signature)
    while len(_PREWARM_TURN_HASH) > _MAX_ACTIVE_PLANS:
        _PREWARM_TURN_HASH.pop(next(iter(_PREWARM_TURN_HASH)))
    while len(_PREWARM_TURN_PDF_PATH) > _MAX_ACTIVE_PLANS:
        _PREWARM_TURN_PDF_PATH.pop(next(iter(_PREWARM_TURN_PDF_PATH)))
    while len(_PREWARM_TURN_GEN) > _MAX_ACTIVE_PLANS:
        _PREWARM_TURN_GEN.pop(next(iter(_PREWARM_TURN_GEN)))
    while len(_PREWARM_TURN_FUTURE) > _MAX_ACTIVE_PLANS:
        _PREWARM_TURN_FUTURE.pop(next(iter(_PREWARM_TURN_FUTURE)))
    # Turn sequences are dropped when their subscription completes (see
    # _forget_subscription). Session sequences are bounded too, but a
    # session with a still-pending callback must never be evicted
    # (round-9 interrogate pin): a missing entry reads as "no newer
    # turn" in the hydration guard, letting the stale completion
    # overwrite the fresh turn's annotations. Evict only idle sessions;
    # if all are pending the bound yields until callbacks complete.
    while len(_PREWARM_SESSION_SEQ) > _MAX_SESSION_SEQS:
        _pending_sids = {key[2] for key in _PREWARM_CALLBACK_ATTACHED}
        _evictable = [s for s in _PREWARM_SESSION_SEQ if s not in _pending_sids]
        if not _evictable:
            break
        _PREWARM_SESSION_SEQ.pop(_evictable[0])
    # _PREWARM_SESSION_RESET_GEN is deliberately never evicted (round-15
    # pin): FIFO-evicting a reset seal reopens the stale rebind it exists
    # to close once per-turn tombstones are also gone. One small int per
    # ever-reset session is the accepted cost.


def _discard_subscriptions_locked(docs_signature: str) -> None:
    """해당 서명의 세션 구독을 모두 제거한다 (호출자는 락 보유)."""
    stale = {key for key in _PREWARM_CALLBACK_ATTACHED if key[0] == docs_signature}
    _PREWARM_CALLBACK_ATTACHED.difference_update(stale)


def note_stream_references(
    sid: str,
    msg_id: str,
    documents: list[Any],
    citations: list[dict[str, Any]],
    *,
    extractor: Callable[[list[Any]], list[dict[str, Any]]] | None = None,
    turn_generation: int | None = None,
) -> ReferencePlan | None:
    """sources/citations 이벤트에서 플랜 계산 + prewarm 1회 제출.

    동일 ``docs_signature`` 와 citations 서명에는 fitz 작업을 1회만 제출하고,
    서명이 바뀌면 새 스냅샷으로 재제출한다. 플랜은 최신 citations 기준으로
    갱신한다. 제출한 future에는 생성 시점에 done 콜백을 1회 부착해 adopt가
    miss나 재제출로 빗나가도 주석이 항상 하이드레이션된다. PDF 미로드 세션에는 아무 것도 하지 않는다. 세션
    락을 잡지 않으며, 투기적 최적화이므로 어떤 실패에도 스트리밍을 깨지 않고
    ``None`` 을 반환한다.
    """
    global _PREWARM_SUBMIT_SEQ
    from common.async_worker import AsyncWorker
    from core.session import SessionManager

    try:
        if not SessionManager.get("pdf_file_path", "", sid):
            return None

        # 빠른 검사: 이미 플랜이 등록되어 있고 인용과 문서 수가 동일한 경우 재계산 바이패스
        peek_file_hash = SessionManager.get("file_hash", None, sid)
        # Submission hash: session hash first, then the documents' own
        # stamped hash (round-3 pin) so a submission before the session
        # hash is published still binds to its document. Finalize-time
        # re-notes after a document replacement are gated separately in
        # _finalize_pdf_side_effects (round-6 pin).
        own_file_hash = peek_file_hash
        # Read the pdf path BEFORE taking _registry_lock (round-11 pin):
        # calling SessionManager inside the registry lock inverts the
        # session→registry order the hydration callback uses — deadlock.
        own_pdf_path = SessionManager.get("pdf_file_path", None, sid)
        if not own_file_hash:
            for doc in documents:
                meta = (
                    doc.get("metadata")
                    if isinstance(doc, dict)
                    else getattr(doc, "metadata", None)
                )
                doc_hash = meta.get("file_hash") if isinstance(meta, dict) else None
                if doc_hash:
                    own_file_hash = doc_hash
                    break
        with _registry_lock:
            # Session-reset turns stay discarded (round-4 interrogate pin):
            # a late note from a pre-reset worker must not re-arm a turn
            # that discard_prewarm_session tombstoned (-2) — re-arming
            # re-captures the post-reset generation at attach and hydrates
            # stale coordinates. Single-turn discards (-1) remain
            # re-armable by a later note (finalize re-note contract).
            if _PREWARM_TURN_FUTURE.get((sid, msg_id)) == -2:
                return None
            existing_plan = _ACTIVE_PLANS.get((sid, msg_id))
            existing_registry_hash = (
                _PREWARM_FILE_HASH.get(existing_plan.docs_signature)
                if existing_plan is not None
                else None
            )

        # 인용구 변경이 없는 동일 호출이면 기존 플랜 즉시 반환. 단, 문서가
        # 교체됐거나 인용이 비워진 최종 확정에서는 낡은 플랜을 재사용하면
        # 안 되므로 플랜 해시(문서+인용 서명)와 레지스트리 해시가 모두
        # 일치할 때만 바이패스한다 (해시가 바뀌면 아래 재제출 경로로 간다).
        if (
            existing_plan is not None
            and not citations
            and len(existing_plan.pages) > 0
            and existing_plan.plan_hash
            == _expected_plan_hash(_docs_signature(documents), citations)
            and existing_registry_hash == own_file_hash
        ):
            return existing_plan

        plan = _build_reference_plan(documents, citations, msg_id)
    except Exception as exc:
        logger.debug("[PREFETCH] 플랜 계산 생략: %s", exc)
        return None
    # 이 턴의 제출 시점 해시는 이 세션에서만 읽는다. 다른 세션이 제출한
    # future를 재사용하더라도 스탬프는 재사용 세션의 해시를 써야 하며,
    # 해시가 다르면 애초에 재사용하지 않고 새로 제출한다.
    effective_generation = turn_generation
    if effective_generation is None:
        try:
            effective_generation = SessionManager.get_session_generation(sid)
        except (AttributeError, TypeError, ValueError):
            effective_generation = None
    with _registry_lock:
        # Session-reset seal (round-14 pin): a note that must recapture its
        # generation (turn_generation=None — the finalize re-note whose
        # captured stamp was evicted) after discard_prewarm_session would
        # rebind a pre-reset turn to the post-reset generation. Refuse it
        # unless an explicit post-reset note already stamped this turn.
        if (
            turn_generation is None
            and effective_generation is not None
            and _PREWARM_SESSION_RESET_GEN.get(sid) == effective_generation
            and (sid, msg_id) not in _PREWARM_TURN_GEN
        ):
            return None
        _ACTIVE_PLANS[(sid, msg_id)] = plan
        _PREWARM_TURN_HASH[(sid, msg_id)] = own_file_hash
        if effective_generation is not None:
            _PREWARM_TURN_GEN[(sid, msg_id)] = effective_generation
        _PREWARM_TURN_PDF_PATH[(sid, msg_id)] = own_pdf_path
        future = _PREWARM_FUTURES.get(plan.docs_signature)
        if (
            future is None
            or _PREWARM_PLAN_HASH.get(plan.docs_signature) != plan.plan_hash
            or plan.docs_signature not in _PREWARM_FILE_HASH
            or own_file_hash is None
            or _PREWARM_FILE_HASH.get(plan.docs_signature) != own_file_hash
        ):
            snapshot = _snapshot_documents(documents, citations)
            if extractor is None:
                from common.utils import extract_annotations_from_docs

                extractor = extract_annotations_from_docs

            async def _prewarm() -> list[dict[str, Any]]:
                return await asyncio.to_thread(extractor, snapshot)

            try:
                future = AsyncWorker().submit(_prewarm())
            except RuntimeError as exc:
                logger.warning("[PREFETCH] prewarm 제출 실패: %s", exc)
                return plan
            _PREWARM_FUTURES[plan.docs_signature] = future
            _PREWARM_FILE_HASH[plan.docs_signature] = own_file_hash
            _PREWARM_PLAN_HASH[plan.docs_signature] = plan.plan_hash
            _evict_if_needed_locked()
        # Stamp a fresh sequence only when this turn's future actually
        # changes. A finalize re-note reusing the pending future must not
        # supersede its own already-attached callback. Compare the future
        # object by identity: a recycled id() address would make a new
        # future read as the dead one and lose its fresh sequence stamp.
        if _PREWARM_TURN_FUTURE.get((sid, msg_id)) is not future:
            _PREWARM_SUBMIT_SEQ += 1
            _PREWARM_TURN_SEQ[(sid, msg_id)] = _PREWARM_SUBMIT_SEQ
            _PREWARM_SESSION_SEQ[sid] = _PREWARM_SUBMIT_SEQ
        _PREWARM_TURN_FUTURE[(sid, msg_id)] = future
        file_hash = own_file_hash

    _attach_prewarm_done_callback(
        future,
        sid,
        msg_id,
        plan.docs_signature,
        plan.plan_hash,
        file_hash,
        turn_generation=effective_generation,
    )
    return plan


def _attach_prewarm_done_callback(
    fut: Future[list[dict[str, Any]]],
    sid: str,
    msg_id: str,
    docs_signature: str,
    plan_hash: str,
    file_hash: str | None,
    *,
    turn_generation: int | None = None,
) -> None:
    """공유 future에 턴별 done 콜백을 한 번만 부착한다.

    생성 시점과 adopt 시점, 그리고 이미 완료된 future를 재사용하는 경로가
    모두 여기를 지나므로 각 턴은 정확히 한 번 하이드레이션된다.
    """
    # The future identity is part of the key: a mid-turn resubmission (the
    # session hash changed) replaces the registry future under the same
    # docs/plan signature, and the new future needs its own subscription.
    # Store the Future object itself (not id(fut)) so the key is compared by
    # identity: CPython address reuse would otherwise let a new future inherit
    # a dead future's callback registration, matching the registry lookup used
    # by tests and by _forget_subscription.
    key = (docs_signature, plan_hash, sid, msg_id, fut)
    with _registry_lock:
        if key in _PREWARM_CALLBACK_ATTACHED:
            return
        _PREWARM_CALLBACK_ATTACHED.add(key)

    from core.session import SessionManager

    try:
        pre_persistence = not (SessionManager.get("messages", [], sid) or [])
        if turn_generation is None:
            # Stream-start generation supplied by the streaming consumer
            # binds the turn to its own lifecycle segment: a late event
            # from a pre-reset worker re-noting after the reset must not
            # re-capture the post-reset generation and hydrate stale
            # coordinates (round-2 interrogate pin, corrected layer).
            turn_generation = SessionManager.get_session_generation(sid)
    except (AttributeError, TypeError, ValueError):
        pre_persistence = False
        turn_generation = None
    with _registry_lock:
        turn_seq = _PREWARM_TURN_SEQ.get((sid, msg_id))

    def _forget_subscription() -> None:
        with _registry_lock:
            _PREWARM_CALLBACK_ATTACHED.discard(key)
            if (
                turn_seq is not None
                and _PREWARM_TURN_SEQ.get((sid, msg_id)) == turn_seq
            ):
                _PREWARM_TURN_SEQ.pop((sid, msg_id), None)

    def _on_done(done: Future[list[dict[str, Any]]]) -> None:
        from core.session import SessionManager

        # 같은 턴의 문서가 영속화된 뒤 서명이 달라졌다면 다른 문서 집합의
        # 좌표다. 스트리밍 중 documents=[]는 아직 영속화 전이므로 허용한다.
        # 타임라인이 살아 있는데 이 턴만 사라졌으면 New Chat/리셋으로 폐기된
        # future다. 빈 타임라인도 리셋의 결과일 수 있으므로, 구독 시점부터
        # 비어 있던 영속화 전 스트리밍에서만 하이드레이션을 허용한다.
        try:
            messages = SessionManager.get("messages", [], sid) or []
            if messages:
                turn_found = False
                for msg in messages:
                    if isinstance(msg, dict) and msg.get("msg_id") == msg_id:
                        turn_found = True
                        if msg.get("error"):
                            # Error turns skip annotation hydration
                            # (_finalize_pdf_side_effects contract); a
                            # prewarm submitted mid-stream must not write
                            # pdf_annotations when it completes later.
                            _forget_subscription()
                            return
                        persisted = msg.get("documents") or []
                        if persisted and _docs_signature(persisted) != docs_signature:
                            _forget_subscription()
                            return
                        break
                if not turn_found:
                    _forget_subscription()
                    return
            elif not pre_persistence:
                _forget_subscription()
                return
        except (AttributeError, TypeError, ValueError) as exc:
            logger.debug("[PREFETCH] 문서 서명 확인 생략: %s", exc)

        # Discard old coordinates when this turn's citations changed. Other
        # sessions share the docs signature but own separate plans, so the
        # check is per turn.
        with _registry_lock:
            active_plan = _ACTIVE_PLANS.get((sid, msg_id))
        if active_plan is not None and active_plan.plan_hash != plan_hash:
            _forget_subscription()
            return
        try:
            _make_prewarm_done_callback(
                sid, docs_signature, file_hash, msg_id, turn_generation, turn_seq
            )(done)
        finally:
            _forget_subscription()

    # add_done_callback은 future가 이미 완료됐으면 콜백을 즉시 호출한다.
    # 콜백은 _registry_lock을 다시 잡으므로 반드시 락 밖에서 부착한다.
    fut.add_done_callback(_on_done)


def _drop_prewarm_future_locked(
    fut: Future[list[dict[str, Any]]], docs_signature: str
) -> None:
    """레지스트리에서 prewarm future 제거 (호출자는 ``_registry_lock`` 보유)."""
    if _PREWARM_FUTURES.get(docs_signature) is fut:
        _PREWARM_FUTURES.pop(docs_signature, None)
        _PREWARM_FILE_HASH.pop(docs_signature, None)
        _discard_subscriptions_locked(docs_signature)


def _make_prewarm_done_callback(
    sid: str,
    docs_signature: str,
    file_hash: str | None = None,
    msg_id: str | None = None,
    turn_generation: int | None = None,
    turn_seq: int | None = None,
) -> Callable[[Future[list[dict[str, Any]]]], None]:
    """prewarm 완료 시 ``SessionManager.pdf_annotations`` 를 채운다.

    워커 스레드에서 실행되므로 ``st.rerun()`` 직접 호출은 금지한다.
    대신 현재 뷰어가 표시 중인 페이지에 해당하는 주석이 생성되었고 답변
    생성 중이 아닐 때만 스레드 안전한 ``request_session_rerun(sid)``를
    요청해 뷰어 컬럼이 즉시 하이라이트를 반영하도록 한다. 성공 시 future는
    레지스트리에 남겨 adopt가 hit로 소비하게 하고(adopt가 제거한다),
    실패·취소·타임아웃 판정에서만 제거한다.
    """

    def _on_done(fut: Future[list[dict[str, Any]]]) -> None:
        from core.session import SessionManager

        try:
            annotations = fut.result(timeout=0)
        except (FutureTimeoutError, TimeoutError) as exc:
            logger.info("[PREFETCH] prewarm 미완료로 폐기: %s", exc)
            with _registry_lock:
                _drop_prewarm_future_locked(fut, docs_signature)
            return
        except (asyncio.CancelledError, FuturesCancelledError) as exc:
            logger.info("[PREFETCH] prewarm 취소로 폐기: %s", exc)
            with _registry_lock:
                _drop_prewarm_future_locked(fut, docs_signature)
            return
        except (OSError, ValueError, TypeError, RuntimeError) as exc:
            logger.warning("[PREFETCH] prewarm 백그라운드 실패로 폐기: %s", exc)
            with _registry_lock:
                _drop_prewarm_future_locked(fut, docs_signature)
            return
        # 성공: future는 레지스트리에 남긴다. adopt가 완료된 future를 hit로
        # 소비하고 그때 제거하므로, 여기서 제거하면 finalize가 miss로 빗나간다.
        # 공유 future의 리스트를 세션에 그대로 저장하면 세션 간 별칭이
        # 생기므로 이 세션 전용 복사본으로 교체한다.
        if isinstance(annotations, list):
            annotations = list(annotations)
        # A later resubmission for the same turn supersedes this future;
        # its late completion must not overwrite the newer hydration.
        # Scoped per (session, turn) so cross-session sharing is unaffected.
        if msg_id is not None:
            with _registry_lock:
                latest_turn_future = _PREWARM_TURN_FUTURE.get((sid, msg_id))
            if latest_turn_future is not None and latest_turn_future is not fut:
                logger.debug(
                    "[PREFETCH] 같은 턴의 새 future로 대체된 prewarm 생략: %s", msg_id
                )
                return
        try:
            # 제출 시점의 해시를 사용한다. 완료 시점의 세션 해시는 그 사이
            # 새 문서가 업로드됐을 수 있어 이전 좌표를 잘못 스탬프한다.
            # 캡처된 해시가 없을 때 세션 해시가 새로 생겼으면 문서가 바뀐
            # 것이므로 건너뛴다. 세션도 여전히 해시가 없으면 제출과 같은
            # 상태이므로 None으로 스탬프한다.
            resolved_hash = file_hash
            if resolved_hash is None and SessionManager.get("file_hash", None, sid):
                logger.debug("[PREFETCH] 제출 해시 없음으로 prewarm 하이드레이션 생략")
                return
            if msg_id is not None and resolved_hash is not None:
                current_hash = SessionManager.get("file_hash", None, sid)
                if current_hash is not None and current_hash != resolved_hash:
                    # Turn-scoped submissions must not hydrate coordinates
                    # captured for a document the session has since
                    # replaced. (Direct legacy callbacks without a turn
                    # keep the stamp-old-hash contract.)
                    logger.debug(
                        "[PREFETCH] 제출 후 해시가 바뀐 prewarm 하이드레이션 생략: %s",
                        msg_id,
                    )
                    return
            if (
                turn_seq is not None
                and msg_id is not None
                and not SessionManager.get("pdf_file_path", None, sid)
            ):
                # The document pointer was cleared after a stamped
                # submission: a pending prewarm must not recreate
                # highlights for a document the session no longer has.
                # Legacy direct callbacks (no submission stamp) keep their
                # existing contract, like the hash guard above.
                logger.debug(
                    "[PREFETCH] 문서가 제거된 세션의 하이드레이션 생략: %s", msg_id
                )
                return
            # Revalidate under the session lock at write time: the attach
            # wrapper checked earlier, but the turn may since have been
            # persisted as an error or the conversation reset. Holding the
            # lock across check+write serializes against both.
            with SessionManager._session_lock_ctx(sid):
                state = SessionManager._fallback_sessions.get(sid)
                if state is None:
                    return
                if msg_id is not None:
                    # Conversation reset bumps the session generation;
                    # a stale turn from before the reset must not write.
                    if (
                        turn_generation is not None
                        and SessionManager.get_session_generation(sid)
                        != turn_generation
                    ):
                        logger.debug(
                            "[PREFETCH] 리셋된 대화의 하이드레이션 생략: %s", msg_id
                        )
                        return
                    turn = next(
                        (
                            m
                            for m in state.get("messages") or []
                            if isinstance(m, dict) and m.get("msg_id") == msg_id
                        ),
                        None,
                    )
                    if turn is not None and turn.get("error"):
                        logger.debug(
                            "[PREFETCH] 턴 상태 변경으로 하이드레이션 생략: %s", msg_id
                        )
                        return
                    if turn is None and state.get("messages"):
                        # Turn vanished from a non-empty timeline (reset
                        # and reseeded, or replaced): stale hydration.
                        logger.debug(
                            "[PREFETCH] 사라진 턴의 하이드레이션 생략: %s", msg_id
                        )
                        return
                    # turn None + empty timeline + same generation:
                    # pre-persistence streaming, allowed (attach wrapper
                    # already validated this shape).
                    # Recheck supersession at write time: a resubmission
                    # may have landed between the outer check and now.
                    with _registry_lock:
                        latest_turn_future = _PREWARM_TURN_FUTURE.get((sid, msg_id))
                    if latest_turn_future is not None and latest_turn_future is not fut:
                        logger.debug(
                            "[PREFETCH] 같은 턴의 새 future로 대체된 prewarm 생략: %s",
                            msg_id,
                        )
                        return
                    # Cross-turn supersession: a newer turn submitted after
                    # this one owns the session's single pdf_annotations
                    # slot, so this stale completion must not overwrite it.
                    if turn_seq is not None:
                        with _registry_lock:
                            latest_seq = _PREWARM_SESSION_SEQ.get(sid)
                        if latest_seq is not None and latest_seq != turn_seq:
                            logger.debug(
                                "[PREFETCH] 새 턴으로 대체된 prewarm 생략: %s",
                                msg_id,
                            )
                            return
                existing = state.get("pdf_annotations")
                if isinstance(existing, dict):
                    had_annotations = bool(existing.get("annotations"))
                else:
                    # 레거시 list 페이로드도 resolve_pdf_annotations가 지원한다.
                    # 여기서 .get()을 호출하면 콜백 예외가 삼켜져 새 좌표가 영구히
                    # 쓰이지 않으므로 리스트 자체를 기존 주석으로 취급한다.
                    had_annotations = bool(existing)
                state["pdf_annotations"] = {
                    "file_hash": resolved_hash,
                    "annotations": annotations,
                    # Writer turn tag (round-8 interrogate pin): error-turn
                    # finalize clears only annotations this turn hydrated.
                    "msg_id": msg_id,
                }
                state.setdefault("_deleted_keys", set()).discard("pdf_annotations")
                SessionManager._mark_dirty_locked(state, {"pdf_annotations"})
            is_list = isinstance(annotations, list)
            if (
                is_list
                and not SessionManager.get("is_generating_answer", False, sid)
                and (had_annotations or bool(annotations))
            ):
                try:
                    current_page = max(
                        1, int(SessionManager.get("current_page", 1, sid) or 1)
                    )
                except (TypeError, ValueError):
                    current_page = 1
                from ui.components.viewer import _page_scoped_annotations

                if _page_scoped_annotations(annotations, current_page) or (
                    had_annotations and not annotations
                ):
                    # 빈 결과도 이전 페이지 하이라이트를 지우므로 갱신이 필요하다.
                    from common.async_worker import request_session_rerun

                    request_session_rerun(sid)
        except (OSError, ValueError, TypeError, RuntimeError) as exc:
            logger.warning("[PREFETCH] prewarm 하이드레이션 실패: %s", exc)

    return _on_done


def captured_prewarm_file_hash(documents: list[Any]) -> str | None:
    """반환할 prewarm의 제출 시점 file_hash (adopt 전에 호출해야 함).

    ``adopt_prewarmed_annotations`` 는 성공 시 future와 함께 해시도
    레지스트리에서 제거하므로, finalize는 adopt 이전에 값을 읽어야 한다.
    """
    with _registry_lock:
        return _PREWARM_FILE_HASH.get(_docs_signature(documents))


def captured_prewarm_pdf_path(sid: str, msg_id: str) -> str | None:
    """제출 시점 pdf_file_path (adopt 전에 호출해야 함; 없으면 None)."""
    with _registry_lock:
        return _PREWARM_TURN_PDF_PATH.get((sid, msg_id))


def captured_prewarm_generation(sid: str, msg_id: str) -> int | None:
    """턴 등록 시점 세대 (없으면 None). finalize 재제출이 이를 재사용한다."""
    with _registry_lock:
        return _PREWARM_TURN_GEN.get((sid, msg_id))


def adopt_prewarmed_annotations(
    sid: str,
    msg_id: str,
    documents: list[Any],
    citations: list[dict[str, Any]],
    *,
    wait_s: float = PREWARM_WAIT_S,
) -> list[dict[str, Any]] | None:
    """최종 확정 시점의 hit/miss 판정 (렌더 스레드 논블로킹).

    문서와 인용 서명을 모두 묶은 플랜 해시로 판정한다: 증분 인용이 도착해
    플랜이 바뀌면 miss이고, finalize의 note 재제출이 최종 스냅샷을 다시
    제출한다. 인용이 비워진 최종 확정에서 낡은 스팬 플랜을 채택하면 안 된다.
    prewarm future 가 확보되면 그 결과를 반환(hit)하고,
    불일치(miss)/미완료이면 ``None`` 을 반환 — 호출자는 동기 폴백 대신
    백그라운드 완료를 기다린다.

    렌더 스레드는 절대 대기하지 않는다: ``future.result(timeout=0)`` 으로
    즉시 판정하고, 미완료 시 done 콜백을 등록한 뒤 ``None`` 을 반환한다
    (rect 없이 렌더). 콜백이 완료 시 ``SessionManager.pdf_annotations``
    를 채우면 뷰어 fragment가 클릭 경로에서 rect를 표시한다. future는
    완료/취소 판정 시점에만 레지스트리에서 제거한다 (pop-then-wait 유실
    방지). ``wait_s`` 는 하위 호환용으로 유지되며 무시된다.
    """
    _ = wait_s  # 하위 호환 시그니처: 렌더 스레드 대기에 사용하지 않음
    _t_join = time.perf_counter()
    expected_docs_signature = _docs_signature(documents)
    expected_plan_hash = _expected_plan_hash(expected_docs_signature, citations)
    with _registry_lock:
        # 이 adopt 시도는 턴 기록을 소비한다. 기록이 있는 턴은 제출 세션의
        # 해시와 레지스트리 future의 해시가 같을 때만 채택한다. 기록이 없는
        # 턴(수동 시드 경로)은 기존 동작을 유지한다.
        turn_hash_present = (sid, msg_id) in _PREWARM_TURN_HASH
        turn_hash = _PREWARM_TURN_HASH.pop((sid, msg_id), None)
        _PREWARM_TURN_PDF_PATH.pop((sid, msg_id), None)
        turn_generation = _PREWARM_TURN_GEN.pop((sid, msg_id), None)
        active = _ACTIVE_PLANS.get((sid, msg_id))
        if active is None or active.docs_signature != expected_docs_signature:
            _ACTIVE_PLANS.pop((sid, msg_id), None)
            return None
        if active.plan_hash != expected_plan_hash:
            _ACTIVE_PLANS.pop((sid, msg_id), None)
            return None
        future = _PREWARM_FUTURES.get(active.docs_signature)
        docs_signature = active.docs_signature
        registry_hash = _PREWARM_FILE_HASH.get(docs_signature)
        _ACTIVE_PLANS.pop((sid, msg_id), None)
    if future is None:
        return None
    if turn_hash_present and registry_hash != turn_hash:
        logger.info("[PREFETCH] prewarm 해시 불일치로 채택 생략 msg_id=%s", msg_id)
        return None
    if turn_generation is not None:
        try:
            from core.session import SessionManager as _SM

            _current_generation = _SM.get_session_generation(sid)
        except (AttributeError, TypeError, ValueError):
            _current_generation = None
        if _current_generation is not None and _current_generation != turn_generation:
            logger.info("[PREFETCH] prewarm 세대 불일치로 채택 생략 msg_id=%s", msg_id)
            return None
    from core.session import SessionManager

    current_hash = SessionManager.get("file_hash", None, sid)
    if (
        turn_hash_present
        and registry_hash is not None
        and current_hash is not None
        and registry_hash != current_hash
    ):
        # The session document was replaced after submission; adopting the
        # old future would hand stale coordinates to the new document.
        logger.info("[PREFETCH] 세션 해시 변경으로 prewarm 채택 생략 msg_id=%s", msg_id)
        return None
    try:
        annotations = future.result(timeout=0)
    except (FutureTimeoutError, TimeoutError):
        _attach_prewarm_done_callback(
            future,
            sid,
            msg_id,
            docs_signature,
            active.plan_hash,
            registry_hash,
        )
        logger.info(
            "[PERF] join-block msg_id=%s took %.3fs prewarmed=pending",
            msg_id,
            time.perf_counter() - _t_join,
        )
        return None
    except (asyncio.CancelledError, FuturesCancelledError) as exc:
        logger.info("[PREFETCH] prewarm 취소로 동기 폴백: %s", exc)
        with _registry_lock:
            _drop_prewarm_future_locked(future, docs_signature)
        return None
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        logger.warning("[PREFETCH] prewarm 실패로 동기 폴백: %s", exc)
        with _registry_lock:
            _drop_prewarm_future_locked(future, docs_signature)
        return None
    with _registry_lock:
        _drop_prewarm_future_locked(future, docs_signature)
    logger.info(
        "[PERF] join-block msg_id=%s took %.3fs prewarmed=hit",
        msg_id,
        time.perf_counter() - _t_join,
    )
    # 공유 future의 리스트를 그대로 반환하면 호출자 세션이 다른 세션과
    # 같은 객체를 변이하게 된다. 채택 세션 전용 복사본을 반환한다.
    return list(annotations) if isinstance(annotations, list) else annotations


def discard_reference_plan(sid: str, msg_id: str) -> None:
    """해당 턴의 활성 플랜을 폐기한다 (취소/오류 턴 정리용)."""
    with _registry_lock:
        _ACTIVE_PLANS.pop((sid, msg_id), None)
        _PREWARM_TURN_HASH.pop((sid, msg_id), None)
        _PREWARM_TURN_PDF_PATH.pop((sid, msg_id), None)
        _PREWARM_TURN_GEN.pop((sid, msg_id), None)
        _PREWARM_TURN_SEQ.pop((sid, msg_id), None)
        # Tombstone instead of pop: a pending future for this turn must
        # recognize itself as superseded when it completes late. A later
        # note for the same turn overwrites the tombstone with its id.
        _PREWARM_TURN_FUTURE[(sid, msg_id)] = -1


def discard_prewarm_session(sid: str) -> None:
    """세션의 모든 prewarm 플랜을 폐기한다 (New Chat 등 대화 리셋용).

    Pending futures must still recognize themselves as superseded when
    they complete late, so the session sequence is bumped rather than
    popped (a missing entry reads as "no newer turn" in the hydration
    guard) and turn futures keep their tombstone instead of vanishing.
    """
    global _PREWARM_SUBMIT_SEQ
    # Read the post-reset generation BEFORE the registry lock (lock order:
    # session -> registry, as in the hydration callback).
    try:
        from core.session import SessionManager

        reset_generation = SessionManager.get_session_generation(sid)
    except (AttributeError, TypeError, ValueError):
        reset_generation = None
    with _registry_lock:
        # Collect from EVERY per-turn registry (round-14 pin): independent
        # FIFO eviction can leave a turn visible only in TURN_GEN / SEQ /
        # PDF_PATH, and such a turn still needs its -2 tombstone.
        msg_ids = {
            msg_id
            for registry in (
                _ACTIVE_PLANS,
                _PREWARM_TURN_HASH,
                _PREWARM_TURN_GEN,
                _PREWARM_TURN_PDF_PATH,
                _PREWARM_TURN_SEQ,
                _PREWARM_TURN_FUTURE,
            )
            for reg_sid, msg_id in registry
            if reg_sid == sid
        }
        for msg_id in msg_ids:
            _ACTIVE_PLANS.pop((sid, msg_id), None)
            _PREWARM_TURN_HASH.pop((sid, msg_id), None)
            _PREWARM_TURN_PDF_PATH.pop((sid, msg_id), None)
            _PREWARM_TURN_GEN.pop((sid, msg_id), None)
            _PREWARM_TURN_SEQ.pop((sid, msg_id), None)
            # -2 (vs discard_reference_plan's -1): session-reset tombstone
            # that note_stream_references refuses to re-arm.
            _PREWARM_TURN_FUTURE[(sid, msg_id)] = -2
        _PREWARM_SUBMIT_SEQ += 1
        _PREWARM_SESSION_SEQ[sid] = _PREWARM_SUBMIT_SEQ
        if reset_generation is not None:
            _PREWARM_SESSION_RESET_GEN[sid] = reset_generation
