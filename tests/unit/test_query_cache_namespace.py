"""
단위 테스트: 쿼리 캐시 키 네임스페이싱 (D17).

D17 은 쿼리 응답 캐시 키를 ``f"{file_hash}~{model}:{query}"`` 로 네임스페이싱하여
같은 질의 문자열이 다른 문서에서 조회/저장될 때 서로 충돌하지 않게 한다.
(교차 문서 의미 충돌 → 이전 문서의 캐시 답변 참조 버그 방지)

검증 대상:
- core.graph._preprocess.preprocess()  : get 경로가 네임스페이스 키를 사용
- core.graph._generate.generate()      : set 경로가 네임스페이스 키를 사용
- 서로 다른 file_hash 가 같은 질의에 대해 서로 다른 키를 생성 (비충돌)

기존 tests/unit/test_query_cache.py 의 패턴(모의 seam, fixture, 하네스)을
그대로 따른다 — Ollama/네트워크 호출은 없다.
"""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from core.graph._graph_core import _QUERY_CACHE_VALUE_VERSION
from core.graph.graph_builder import generate, preprocess
from core.session import SessionManager


# ----------------------------------------------------------------------------
# Fixtures / helpers (test_query_cache.py 의 패턴을 그대로 재사용)
# ----------------------------------------------------------------------------
def _base_config(session_id: str = "test-session-1") -> dict:
    """LangGraph RunnableConfig 형태의 실행 설정."""
    return {"configurable": {"session_id": session_id, "thread_id": session_id}}


def _base_state(query: str = "what is RAG?", **overrides: object) -> dict:
    """GraphState 필드에 맞는 상태 dict 생성."""
    state = {
        "input": query,
        "intent": None,
        "route": "generate",
        "search_queries": [],
        "relevant_docs": [],
        "response": None,
        "thought": None,
        "performance": None,
        "search_weights": None,
        "is_cached": False,
        "cached_response": None,
        "retry_count": 0,
    }
    state.update(overrides)
    return state


def _make_cache_manager(get_return: object) -> MagicMock:
    """get() 이 get_return 을 반환하는 CacheManager 페이크."""
    cm = MagicMock()
    cm.get = AsyncMock(return_value=get_return)
    cm.set = AsyncMock()
    return cm


# ----------------------------------------------------------------------------
# (a) get 경로: file_hash 가 네임스페이스 키로 조회된다
# ----------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_get_uses_namespaced_key(monkeypatch):
    """file_hash="abc123" 세션에서 preprocess 의 get() 은 "abc123~<model>:<query>" 로 호출."""
    monkeypatch.setattr("core.graph._preprocess.QUERY_CACHE_ENABLED", True)
    monkeypatch.setattr("core.graph._preprocess.QUERY_CACHE_MIN_CONF", 0.85)

    sid = "ns-session-get"
    SessionManager.set("file_hash", "abc123", session_id=sid)

    fake_cm = _make_cache_manager(
        {
            "response": "cached answer",
            "confidence": 0.99,
            "version": _QUERY_CACHE_VALUE_VERSION,
        }
    )
    state = _base_state("reusable query")
    try:
        with (
            patch("core.graph._preprocess.get_cache_manager", return_value=fake_cm),
            patch(
                "core.graph._preprocess._ensure_query_cache_embedder",
                new=AsyncMock(),
            ),
        ):
            result = await preprocess(state, _base_config(sid), writer=None)

        fake_cm.get.assert_called_once_with(
            "abc123~~:reusable query", use_semantic=True, query_embedding=None
        )
        assert result["is_cached"] is True
    finally:
        SessionManager.delete("file_hash", session_id=sid)


# ----------------------------------------------------------------------------
# (b) set 경로: file_hash 가 네임스페이스 키로 저장된다
# ----------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_set_uses_namespaced_key(monkeypatch):
    """file_hash="abc123" 세션에서 generate 의 set() 은 "abc123~<model>:<query>" 로 호출."""
    monkeypatch.setattr("core.graph._generate.QUERY_CACHE_ENABLED", True)
    # 저장 게이트(신뢰도)만 낮춰 폴백 confidence(0.5)가 통과하도록 한다.
    monkeypatch.setattr("core.graph._generate.QUERY_CACHE_MIN_CONF", 0.0)

    sid = "ns-session-set"
    SessionManager.set("file_hash", "abc123", session_id=sid)

    llm = MagicMock()
    llm.bind.return_value = llm

    async def fake_astream(*args, **kwargs):
        chunk = SimpleNamespace(content="hello there", response_metadata={})
        yield chunk

    llm.astream = fake_astream
    llm._convert_chunk_to_thought_and_content = lambda chunk: (chunk.content, None)

    state = _base_state(
        "reusable query",
        intent="general",
        is_cached=False,
        cached_response=None,
        relevant_docs=[],
    )
    config = _base_config(sid)
    config["configurable"]["llm"] = llm

    fake_cm = _make_cache_manager(None)
    captured_events: list[dict] = []
    try:
        with (
            patch("core.graph._generate.get_cache_manager", return_value=fake_cm),
            patch(
                "core.graph._generate._ensure_query_cache_embedder",
                new=AsyncMock(),
            ),
            patch(
                "core.graph._glue.adispatch_custom_event",
                side_effect=lambda name, data, config=None: captured_events.append(
                    {"name": name, "data": dict(data)}
                ),
            ),
        ):
            result = await generate(state, config, writer=None)

            # Task2: set은 크리티컬 패스 밖 백그라운드 예약이므로, 패치 스코프
            # 안에서 예약을 정산한 뒤 키를 단언한다 (동기 호출 가정 금지).
            for _ in range(200):
                if fake_cm.set.call_count:
                    break
                await asyncio.sleep(0.01)
        fake_cm.set.assert_called_once()
        (key,) = fake_cm.set.call_args.args[:1]
        assert key == "abc123~~:reusable query"
        assert result["response"]
    finally:
        SessionManager.delete("file_hash", session_id=sid)


# ----------------------------------------------------------------------------
# (c) 서로 다른 file_hash 는 같은 질의라도 다른 키를 생성한다
# ----------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_different_file_hashes_do_not_collide(monkeypatch):
    """같은 질의 문자열이어도 file_hash 가 다르면 get() 키가 달라야 한다."""
    monkeypatch.setattr("core.graph._preprocess.QUERY_CACHE_ENABLED", True)
    monkeypatch.setattr("core.graph._preprocess.QUERY_CACHE_MIN_CONF", 0.85)

    keys: list[str] = []
    for sid, file_hash in (("ns-session-a", "abc123"), ("ns-session-b", "def456")):
        SessionManager.set("file_hash", file_hash, session_id=sid)
        fake_cm = _make_cache_manager(
            {
                "response": "cached answer",
                "confidence": 0.99,
                "version": _QUERY_CACHE_VALUE_VERSION,
            }
        )
        state = _base_state("reusable query")
        try:
            with (
                patch(
                    "core.graph._preprocess.get_cache_manager",
                    return_value=fake_cm,
                ),
                patch(
                    "core.graph._preprocess._ensure_query_cache_embedder",
                    new=AsyncMock(),
                ),
            ):
                await preprocess(state, _base_config(sid), writer=None)
            keys.append(fake_cm.get.call_args.args[0])
        finally:
            SessionManager.delete("file_hash", session_id=sid)

    assert keys == ["abc123~~:reusable query", "def456~~:reusable query"]
    assert keys[0] != keys[1]


# ----------------------------------------------------------------------------
# (c2) 세션 해시가 중간에 교체돼도 고정(pinned) 빌드 해시로 조회해야 한다
# ----------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_get_uses_pinned_config_hash_not_session(monkeypatch):
    """prepare가 config에 실은 file_hash가 세션 해시보다 우선한다.

    동시 업로드로 세션 file_hash가 NEWBUILDHASH로 교체된 뒤에도, 이 질의는
    OLD 빌드에 고정돼 있으므로 캐시 조회는 OLD 네임스페이스에서 해야 한다.
    """
    monkeypatch.setattr("core.graph._preprocess.QUERY_CACHE_ENABLED", True)
    monkeypatch.setattr("core.graph._preprocess.QUERY_CACHE_MIN_CONF", 0.85)

    sid = "ns-session-pinned-get"
    SessionManager.set("file_hash", "NEWBUILDHASH", session_id=sid)

    fake_cm = _make_cache_manager(
        {
            "response": "cached answer",
            "confidence": 0.99,
            "version": _QUERY_CACHE_VALUE_VERSION,
        }
    )
    config = _base_config(sid)
    config["configurable"]["file_hash"] = "OLDBUILDHASH"
    try:
        with (
            patch("core.graph._preprocess.get_cache_manager", return_value=fake_cm),
            patch(
                "core.graph._preprocess._ensure_query_cache_embedder",
                new=AsyncMock(),
            ),
        ):
            await preprocess(_base_state("pinned query"), config, writer=None)
        assert fake_cm.get.call_args.args[0].startswith("OLDBUILDHASH~")
    finally:
        SessionManager.delete("file_hash", session_id=sid)


@pytest.mark.asyncio
async def test_set_uses_pinned_config_hash_not_session(monkeypatch):
    """생성 도중 세션 해시가 교체돼도 캐시 쓰기는 질의의 빌드 해시에 묶인다."""
    monkeypatch.setattr("core.graph._generate.QUERY_CACHE_ENABLED", True)
    monkeypatch.setattr("core.graph._generate.QUERY_CACHE_MIN_CONF", 0.0)

    sid = "ns-session-pinned-set"
    SessionManager.set("file_hash", "NEWBUILDHASH", session_id=sid)

    llm = MagicMock()
    llm.bind.return_value = llm

    async def fake_astream(*args, **kwargs):
        # Concurrent upload replaces the session hash mid-generation.
        SessionManager.set("file_hash", "NEWBUILDHASH", session_id=sid)
        yield SimpleNamespace(content="hello there", response_metadata={})

    llm.astream = fake_astream
    llm._convert_chunk_to_thought_and_content = lambda chunk: (chunk.content, None)

    state = _base_state("pinned query", intent="general", relevant_docs=[])
    config = _base_config(sid)
    config["configurable"]["llm"] = llm
    config["configurable"]["file_hash"] = "OLDBUILDHASH"

    fake_cm = _make_cache_manager(None)
    try:
        with (
            patch("core.graph._generate.get_cache_manager", return_value=fake_cm),
            patch(
                "core.graph._generate._ensure_query_cache_embedder",
                new=AsyncMock(),
            ),
        ):
            await generate(state, config, writer=None)
            for _ in range(200):
                if fake_cm.set.call_count:
                    break
                await asyncio.sleep(0.01)
        assert fake_cm.set.call_args.args[0].startswith("OLDBUILDHASH~")
    finally:
        SessionManager.delete("file_hash", session_id=sid)


@pytest.mark.asyncio
async def test_cached_replay_drops_citations_absent_from_docs():
    """캐시 인용은 현재 문서 멤버십을 통과한 것만 재생한다 (docs가 있을 때)."""
    from langchain_core.documents import Document

    from core.graph._graph_core import _doc_stable_id

    doc = Document(
        page_content="real content alpha beta",
        metadata={"page": 1, "source": "doc.pdf"},
    )
    real_id = _doc_stable_id(doc)
    state = _base_state(
        "cached query",
        relevant_docs=[doc],
        intent="general",
        is_cached=True,
        cached_response="cached old answer",
        cached_citations=[
            {"doc_id": real_id, "text_span": "real", "section": "S", "page": 1},
            {"doc_id": "STALE999", "text_span": "x", "section": "s", "page": 1},
        ],
    )
    config = _base_config("ns-session-replay")
    config["configurable"]["llm"] = MagicMock()
    result = await generate(state, config, writer=None)
    assert [c.get("doc_id") for c in result["citations"]] == [real_id]


# ----------------------------------------------------------------------------
# (d) 같은 문서·질의라도 LLM 모델이 바뀌면 캐시를 공유하지 않는다
# ----------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_different_models_do_not_share_cached_answer(monkeypatch):
    monkeypatch.setattr("core.graph._preprocess.QUERY_CACHE_ENABLED", True)
    monkeypatch.setattr("core.graph._preprocess.QUERY_CACHE_MIN_CONF", 0.85)

    sid = "ns-session-model-switch"
    SessionManager.set("file_hash", "abc123", session_id=sid)
    keys: list[str] = []
    try:
        for model in ("model-a", "model-b"):
            SessionManager.set("last_selected_model", model, session_id=sid)
            fake_cm = _make_cache_manager(
                {
                    "response": "cached answer",
                    "confidence": 0.99,
                    "version": _QUERY_CACHE_VALUE_VERSION,
                }
            )
            with (
                patch("core.graph._preprocess.get_cache_manager", return_value=fake_cm),
                patch(
                    "core.graph._preprocess._ensure_query_cache_embedder",
                    new=AsyncMock(),
                ),
            ):
                await preprocess(
                    _base_state("reusable query"), _base_config(sid), writer=None
                )
            keys.append(fake_cm.get.call_args.args[0])
    finally:
        SessionManager.delete("file_hash", session_id=sid)
        SessionManager.delete("last_selected_model", session_id=sid)

    assert keys[0] != keys[1]
    assert "model-a" in keys[0]
    assert "model-b" in keys[1]
