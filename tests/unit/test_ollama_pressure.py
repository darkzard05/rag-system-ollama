"""
F4 검증: Ollama 인지형 리소스 퇴출 폴백.

기본 배포(backend=Ollama)는 별도 프로세스라 torch.cuda 미사용 → 기존 VRAM 퇴출
로직이 영원히 발동하지 않는 dead-code였다. ENABLE_OLLAMA_PRESSURE_FALLBACK +
호스트 RAM > 90% 에서 퇴출이 실제로 발동하는지 검증한다.

헤르메틱: torch.cuda.is_available / common.system_pressure.host_pressure_exceeded /
common.config 를 모두 스텁 — 실 모델/네트워크/GPU 호출 없이 CI 에서 green 이어야 함.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import common.config as config_mod
from common.system_pressure import (
    ollama_backend_active,
    ollama_pressure_fallback_active,
)
from core.model_loader import ModelManager
from core.resource_manager import ModelPool


def _make_pool(items: int = 1) -> ModelPool:
    """비어있지 않은 풀을 생성해 _evict_one 이 항상 성공하도록."""
    pool = ModelPool(name="model", item_limit=5, byte_limit=1024 * 1024 * 512)
    for i in range(items):
        pool._pool[f"m{i}"] = object()
    return pool


def _patch_backend(monkeypatch, ollama: bool) -> None:
    """DEFAULT_EMBEDDING_MODEL 로 Ollama 백엔드 여부를 강제."""
    monkeypatch.setattr(
        config_mod,
        "DEFAULT_EMBEDDING_MODEL",
        "nomic-embed-text-v2-moe" if ollama else "BAAI/bge-m3",
    )


async def _async_true() -> bool:
    return True


# ---------------------------------------------------------------------------
# Baseline: 기존(수정 전) 동작 핀 - CUDA 경로 안 탈 때 호스트 RAM 압력 없으면 미발동
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_baseline_no_cuda_no_eviction(monkeypatch):
    """torch.cuda.is_available()=False + 플래그 ON + Ollama 여도,
    호스트 RAM 압력이 없으면 퇴출 안 함 — 수정 전 dead-code 계약."""
    _patch_backend(monkeypatch, ollama=True)
    with (
        patch("torch.cuda.is_available", return_value=False),
        patch("core.resource_manager._host_pressure_exceeded", return_value=False),
        patch("core.resource_manager._ollama_backend_active", return_value=True),
    ):
        pool = _make_pool()
        result = await pool.check_vram_pressure()
    assert result is False


# ---------------------------------------------------------------------------
# F6: torch 미임포트 상태 — reserved는 정의상 0이므로 검사는 스킵(콜드 임포트 회피)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_skip_cuda_check_when_torch_not_imported(monkeypatch):
    """torch가 sys.modules에 없으면 CUDA 압력 검사는 스킵된다.

    회귀 배경: 체크가 콜드 `import torch`(~5s 실측)를 직렬화시켜 첫 모델
    빌드/임베더 프리워밍을 지연시켰다. 미임포트 상태에서 reserved는
    정의상 0(할당자 부재)이라 검사 결과는 항상 "압력 없음"과 동일하다.
    """
    import sys

    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.delitem(sys.modules, "torch.cuda", raising=False)
    pool = _make_pool()
    with patch.object(pool, "_evict_one") as evict:
        result = await pool.check_vram_pressure()
    assert result is False
    evict.assert_not_called()
    assert "torch" not in sys.modules, "check must not cold-import torch"


@pytest.mark.asyncio
async def test_cuda_pressure_fires_when_torch_present():
    """torch가 이미 임포트된 상태에서는 CUDA 압력 경로가 기존대로 발동한다 (스킵 쌍)."""
    import torch  # noqa: F401 — presence guarantee

    pool = _make_pool()
    fake_props = MagicMock()
    fake_props.total_memory = 1000 * 1024 * 1024  # 1000 MB
    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.current_device", return_value=0),
        patch("torch.cuda.get_device_properties", return_value=fake_props),
        patch("torch.cuda.memory_reserved", return_value=950 * 1024 * 1024),  # 95%
        patch("core.resource_manager.eviction_allowed", return_value=True),
        # AsyncMock (patch.object default for async methods) — awaiting the
        # mock consumes its coroutine; a side_effect lambda returning a
        # coroutine would leak it un-awaited under AsyncMock semantics.
        patch.object(pool, "_evict_one", new_callable=AsyncMock) as evict,
    ):
        result = await pool.check_vram_pressure()
    assert result is True
    evict.assert_awaited_once()


# ---------------------------------------------------------------------------
# Failing-first: 수정 후 동작 증명 - Ollama + RAM>90% → 퇴출 발동
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ollama_fallback_fires_eviction_at_92pct(monkeypatch):
    """torch.cuda=False + RAM 92% + 플래그 ON + Ollama → True 및 _evict_one 호출."""
    _patch_backend(monkeypatch, ollama=True)
    monkeypatch.setattr("core.resource_manager.ENABLE_OLLAMA_PRESSURE_FALLBACK", True)
    with (
        patch("torch.cuda.is_available", return_value=False),
        patch("core.resource_manager._host_pressure_exceeded", return_value=True),
        patch("core.resource_manager._ollama_backend_active", return_value=True),
    ):
        pool = _make_pool()
        with patch.object(pool, "_evict_one", new=MagicMock()) as evict:
            evict.side_effect = lambda: _async_true()
            result = await pool.check_vram_pressure()
    assert result is True
    assert evict.called


# ---------------------------------------------------------------------------
# Regression: 플래그 OFF 시 92% 에서도 퇴출 안 함 (기존 동작 보존)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_flag_off_disables_fallback(monkeypatch):
    """플래그 OFF + RAM 92% + Ollama 여도 퇴출 안 함 (구 동작)."""
    _patch_backend(monkeypatch, ollama=True)
    with (
        patch("torch.cuda.is_available", return_value=False),
        patch("core.resource_manager._host_pressure_exceeded", return_value=True),
        patch("core.resource_manager._ollama_backend_active", return_value=True),
        patch("core.resource_manager.ENABLE_OLLAMA_PRESSURE_FALLBACK", False),
    ):
        pool = _make_pool()
        result = await pool.check_vram_pressure()
    assert result is False


@pytest.mark.asyncio
async def test_hf_backend_not_triggered_by_host_ram(monkeypatch):
    """backend=HF(torch.cuda=False 시뮬)에서 호스트 RAM>90% 는 폴백 무관 퇴출 안 함."""
    _patch_backend(monkeypatch, ollama=False)
    with (
        patch("torch.cuda.is_available", return_value=False),
        patch("core.resource_manager._host_pressure_exceeded", return_value=True),
        patch("core.resource_manager._ollama_backend_active", return_value=False),
        patch("core.resource_manager.ENABLE_OLLAMA_PRESSURE_FALLBACK", True),
    ):
        pool = _make_pool()
        result = await pool.check_vram_pressure()
    assert result is False


# ---------------------------------------------------------------------------
# ModelManager._check_memory_pressure 동일 계약
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_model_manager_ollama_fallback_detects_pressure(monkeypatch):
    """ModelManager 도 Ollama + RAM>90% + 플래그 ON 이면 True 반환 (감지만, 퇴출 없음).

    C15: _check_memory_pressure 는 압력 감지만 수행 — 퇴출 부작용은 ModelPool
    으로 이관되어 제거되었으므로 이 테스트는 더 이상 퇴출 로직을 참조하지 않는다.
    eviction_allowed 는 전역 30s 쿨다운에 영향받지 않도록 스텁한다 (감지 계약만 검증).
    """
    _patch_backend(monkeypatch, ollama=True)
    monkeypatch.setattr("core.model_loader.ENABLE_OLLAMA_PRESSURE_FALLBACK", True)
    with (
        patch("torch.cuda.is_available", return_value=False),
        patch("core.model_loader._host_pressure_exceeded", return_value=True),
        patch("core.model_loader._ollama_backend_active", return_value=True),
        patch("core.model_loader.eviction_allowed", return_value=True),
    ):
        result = await ModelManager._check_memory_pressure()
    assert result is True


@pytest.mark.asyncio
async def test_model_manager_flag_off_no_fallback(monkeypatch):
    """ModelManager 플래그 OFF + RAM>90% 에서 퇴출 안 함.

    시스템 RAM 경로(_check_memory_pressure 세 번째 폴백: mem.percent > 95)를
    함께 스텁하지 않으면 실제 호스트 RAM 이 95% 를 넘는 환경에서 이 테스트가
    flaky 하게 실패한다 (플래그 OFF 로 Ollama 경로만 막히고 시스템 RAM 경로가
    그대로 True 를 반환). psutil.virtual_memory 를 낮은 percent 로 고정해
    시스템 RAM 경로를 차단한다.
    """
    _patch_backend(monkeypatch, ollama=True)
    with (
        patch("torch.cuda.is_available", return_value=False),
        patch("core.model_loader._host_pressure_exceeded", return_value=True),
        patch("core.model_loader._ollama_backend_active", return_value=True),
        patch("core.model_loader.ENABLE_OLLAMA_PRESSURE_FALLBACK", False),
        patch(
            "psutil.virtual_memory",
            return_value=MagicMock(percent=50),
        ),
    ):
        result = await ModelManager._check_memory_pressure()
    assert result is False


# ---------------------------------------------------------------------------
# ModelManager 시스템 RAM 폴백 (>95) 감지 계약 — 퇴출 부작용 없음 (C15)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_model_manager_system_ram_fallback_detects_pressure(monkeypatch):
    """mem.percent > 95: 시스템 RAM 폴백 경로가 압력을 감지해 True 반환 (퇴출 없음)."""
    _patch_backend(monkeypatch, ollama=True)
    with (
        patch("torch.cuda.is_available", return_value=False),
        patch("core.model_loader._host_pressure_exceeded", return_value=False),
        patch("core.model_loader._ollama_backend_active", return_value=True),
        patch("core.model_loader.ENABLE_OLLAMA_PRESSURE_FALLBACK", True),
        patch("psutil.virtual_memory", return_value=MagicMock(percent=96)),
    ):
        result = await ModelManager._check_memory_pressure()
    assert result is True


@pytest.mark.asyncio
async def test_model_manager_system_ram_fallback_boundary_95(monkeypatch):
    """경계 계약 유지: mem.percent == 95 는 (>95) 초과가 아니므로 False."""
    _patch_backend(monkeypatch, ollama=True)
    with (
        patch("torch.cuda.is_available", return_value=False),
        patch("core.model_loader._host_pressure_exceeded", return_value=False),
        patch("core.model_loader._ollama_backend_active", return_value=True),
        patch("core.model_loader.ENABLE_OLLAMA_PRESSURE_FALLBACK", True),
        patch("psutil.virtual_memory", return_value=MagicMock(percent=95)),
    ):
        result = await ModelManager._check_memory_pressure()
    assert result is False


# ---------------------------------------------------------------------------
# Helper 단위
# ---------------------------------------------------------------------------


def test_ollama_backend_active_default_is_ollama(monkeypatch):
    """기본 DEFAULT_EMBEDDING_MODEL(nomic-embed-text-v2-moe) 는 Ollama 백엔드."""
    _patch_backend(monkeypatch, ollama=True)
    assert ollama_backend_active() is True


def test_ollama_backend_active_false_for_hf(monkeypatch):
    """'/' 포함 HF 모델명은 Ollama 백엔드 아님."""
    _patch_backend(monkeypatch, ollama=False)
    assert ollama_backend_active() is False


def test_flag_export_default_false():
    """ENABLE_OLLAMA_PRESSURE_FALLBACK 는 기본 배포에서 False 로 export.

    cfecea0(F3): 핸들 evict 가 Ollama host RAM 을 해방하지 못해 무효한
    퇴출→재로드만 유발하므로 기본 비활성화. 실제 메모리 반납은 Ollama
    keep_alive=0 호출이 필요하다(후속 개선 과제).
    """
    assert ollama_pressure_fallback_active() is False
