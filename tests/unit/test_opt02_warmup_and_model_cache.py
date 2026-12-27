"""OPT-02: 프로세스 전역 프리웜 라이프사이클 + Ollama 모델 목록 TTL 캐시 검증.

프리웜 가드는 "제출 1회 = 완료" 일회성이 아니라 상태 기계다: running 중
중복 제출 금지, 양보/경합 시 유한 백오프 재시도, 유휴 VRAM 언로드 후 re-arm.
모두 프로세스 전역(st.cache_resource) 상태에서 관찰 가능해야 한다.
"""

from __future__ import annotations

import inspect
import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import src.main as main_module

import core._loaders as loaders


def _reset_models_cache() -> None:
    loaders.clear_available_models_cache()


def test_fetch_available_models_cached_hits_cache() -> None:
    """동일 TTL 내 재조회는 ollama.Client.list()를 다시 호출하지 않는다."""
    _reset_models_cache()
    fake_client = MagicMock()
    fake_client.list.return_value = {"models": [{"model": "m-b"}, {"model": "m-a"}]}

    with patch("ollama.Client", return_value=fake_client) as client_cls:
        first = loaders._fetch_available_models_cached()
        second = loaders._fetch_available_models_cached()

    assert first == ["m-a", "m-b"]
    assert second == ["m-a", "m-b"]
    client_cls.assert_called_once()


def test_fetch_available_models_cached_expires_after_ttl() -> None:
    """TTL 경과 후에는 재조회한다."""
    _reset_models_cache()
    fake_client = MagicMock()
    fake_client.list.return_value = {"models": [{"model": "m-a"}]}

    with patch("ollama.Client", return_value=fake_client) as client_cls:
        loaders._fetch_available_models_cached()
        with patch.object(loaders, "_MODELS_CACHE_TTL_SECONDS", -1.0):
            loaders._fetch_available_models_cached()

    assert client_cls.call_count == 2


def test_fetch_available_models_cached_caches_failure_only_briefly() -> None:
    """조회 실패는 짧은 TTL로만 캐시해 Ollama 기동 후 빠르게 복구된다."""
    _reset_models_cache()
    fake_client = MagicMock()
    fake_client.list.side_effect = [RuntimeError("down"), {"models": [{"model": "m"}]}]

    with patch("ollama.Client", return_value=fake_client):
        assert loaders._fetch_available_models_cached() == []
        # 실패 TTL 이내에는 재호출하지 않는다 (매 요청 5s 타임아웃 방지).
        assert loaders._fetch_available_models_cached() == []
        # 실패 TTL 경과 후에는 재조회해 복구한다.
        with patch.object(loaders, "_MODELS_FAILURE_TTL_SECONDS", -1.0):
            assert loaders._fetch_available_models_cached() == ["m"]


def test_clear_available_models_cache_forces_refetch() -> None:
    """새로고침 경로(clear)는 다음 호출에서 재조회한다."""
    _reset_models_cache()
    fake_client = MagicMock()
    fake_client.list.return_value = {"models": [{"model": "m"}]}

    with patch("ollama.Client", return_value=fake_client) as client_cls:
        loaders._fetch_available_models_cached()
        loaders.clear_available_models_cache()
        loaders._fetch_available_models_cached()

    assert client_cls.call_count == 2


def test_warmup_guard_is_process_global_not_session_scoped() -> None:
    """프리웜 상태는 session_state가 아니라 프로세스 전역 리소스 캐시여야 한다."""
    assert hasattr(main_module._warmup_lifecycle, "clear"), (
        "st.cache_resource 싱글턴이어야 프로세스 단위 상태가 보장된다"
    )
    trigger_source = inspect.getsource(main_module._trigger_global_warmup)
    assert "_async_worker.submit" in trigger_source
    assert "_warmup_submitted" not in trigger_source
    main_source = inspect.getsource(main_module)
    assert 'st.session_state.get("_warmup_submitted"' not in main_source


def test_warmup_guard_submits_once_while_running_then_rearms() -> None:
    """running 중 중복 제출은 막고, needs-rearm(언로드 후)은 재제출을 허용한다."""
    main_module._warmup_lifecycle.clear()
    state = main_module._warmup_lifecycle()
    state["status"] = "pending"
    try:
        with patch.object(main_module, "_async_worker") as worker:
            worker.submit.side_effect = lambda coro: coro.close()
            main_module._trigger_global_warmup()  # pending -> running, submit 1
            main_module._trigger_global_warmup()  # running -> skip
            assert worker.submit.call_count == 1
            state["status"] = "needs-rearm"
            main_module._trigger_global_warmup()  # needs-rearm -> running, submit 2
            assert worker.submit.call_count == 2
    finally:
        main_module._warmup_lifecycle.clear()


@pytest.mark.asyncio
async def test_warmup_retry_completes_after_transient_yields(monkeypatch) -> None:
    """1회 양보/yield는 영구 포기가 아니다: 백오프 재시도 후 완료로 수렴한다."""
    monkeypatch.setattr(main_module, "_WARMUP_RETRY_BACKOFF_S", (0.0, 0.0, 0.0))
    outcomes = iter(["yielded", "ollama_down", "completed"])

    async def fake_attempt() -> str:
        return next(outcomes)

    monkeypatch.setattr(main_module, "_warmup_models", fake_attempt)
    main_module._warmup_lifecycle.clear()
    state = main_module._warmup_lifecycle()
    state["status"] = "running"  # 트리거가 설정한 상태로 간주
    try:
        await main_module._warmup_with_retry()
        assert state["status"] == "completed"
    finally:
        main_module._warmup_lifecycle.clear()


@pytest.mark.asyncio
async def test_warmup_retry_budget_exhaustion_marks_aborted(monkeypatch) -> None:
    """예산 소진 시 aborted를 남기고 종료한다 (이후 re-arm으로 재제출 가능)."""
    monkeypatch.setattr(main_module, "_WARMUP_RETRY_BACKOFF_S", (0.0, 0.0))
    attempts = 0

    async def fake_attempt() -> str:
        nonlocal attempts
        attempts += 1
        return "yielded"

    monkeypatch.setattr(main_module, "_warmup_models", fake_attempt)
    main_module._warmup_lifecycle.clear()
    state = main_module._warmup_lifecycle()
    state["status"] = "running"
    try:
        await main_module._warmup_with_retry()
        assert state["status"] == "aborted"
        assert attempts == 3  # backoff 2개 -> 시도 3회
    finally:
        main_module._warmup_lifecycle.clear()


def test_idle_vram_unload_rearms_warmup() -> None:
    """유휴 VRAM 언로드 완료 후 status가 needs-rearm이 되고 다음 트리거가 재제출한다."""
    from core.session import SessionManager

    SessionManager.reset()
    main_module._warmup_lifecycle.clear()
    state = main_module._warmup_lifecycle()
    state["status"] = "completed"  # 프리웜이 모델을 올려둔 상태
    try:
        with patch("core.model_loader.ModelManager.clear_vram", new_callable=AsyncMock):
            main_module._check_windows_integrity(uptime_seconds=3600.0)
            deadline = time.monotonic() + 5.0
            while state["status"] != "needs-rearm" and time.monotonic() < deadline:
                time.sleep(0.05)
        assert state["status"] == "needs-rearm", (
            "clear_vram 완료 콜백이 프리워밍 re-arm 상태를 설정해야 한다"
        )
        with patch.object(main_module, "_async_worker") as worker:
            worker.submit.side_effect = lambda coro: coro.close()
            main_module._trigger_global_warmup()
            assert worker.submit.call_count == 1
    finally:
        main_module._warmup_lifecycle.clear()
        SessionManager.reset()


def test_model_list_cache_is_process_global_core_ttl() -> None:
    """모델 목록 캐시는 세션 스코프 st.cache_data가 아니라 코어 전역 TTL 캐시."""
    main_source = inspect.getsource(main_module)
    assert (
        "@st.cache_data(ttl=300, show_spinner=False)\ndef _get_available_models"
        not in (main_source)
    )
    assert "clear_available_models_cache" in main_source, (
        "새로고침 경로가 코어 TTL 캐시를 무효화해야 한다"
    )
    assert hasattr(loaders, "_models_cache_lock")
    assert hasattr(loaders, "clear_available_models_cache")


def test_boot_warmup_thread_is_singleton(monkeypatch: pytest.MonkeyPatch) -> None:
    """모델 목록 부트 웜업은 rerun마다 스레드를 재생성하지 않는다.

    구 검사는 ``hasattr(..., "clear")`` + 소스 내 ``threading.Thread``
    substring뿐이라 singleton 계약을 검증하지 못했다 — 프로덕션이 rerun마다
    스레드를 다시 생성해도 통과했다. 이제 캐시를 비운 뒤 두 번 호출해
    스레드 생성 횟수로 계약을 행동 검증한다.
    """
    fn = main_module._start_model_list_warmup
    fn.clear()
    created: list[str] = []

    class _FakeThread:
        def __init__(self, *args: object, **kwargs: object) -> None:
            created.append(str(kwargs.get("name", "")))

        def start(self) -> None:
            pass

    monkeypatch.setattr(main_module.threading, "Thread", _FakeThread)
    try:
        assert fn() is True
        first_call = list(created)
        assert first_call == ["model-list-warmup", "heavy-import-warmup"]
        assert fn() is True
        assert created == first_call, "rerun이 웜업 스레드를 재생성하면 안 된다"
    finally:
        fn.clear()
