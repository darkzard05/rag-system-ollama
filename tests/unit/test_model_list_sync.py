from unittest.mock import patch

from common.config import DEFAULT_OLLAMA_MODEL, MSG_ERROR_OLLAMA_NOT_RUNNING
from main import _load_available_models


def test_model_list_sync():
    """전역 캐시 업데이트 시 모델 목록 동기화 검증.

    도달성 판별은 여기서 다루지 않는다 — cached 목록은 금지된 추론
    출처이며 verdict의 유일한 소유자는 live probe
    (core._loaders._quick_probe_port / resolve_available_models_for_ui)다
    (GATE: tests/unit/test_settings_reachability_gate.py).
    """
    with patch(
        "main._get_available_models_cached",
        return_value=["qwen3:4b", "deepseek-r1:7b"],
    ):
        models = _load_available_models(non_blocking_fallback=False)
        assert "qwen3:4b" in models
        assert "deepseek-r1:7b" in models

    with patch(
        "main._get_available_models_cached",
        return_value=[MSG_ERROR_OLLAMA_NOT_RUNNING],
    ):
        models = _load_available_models(non_blocking_fallback=False)
        assert models == [DEFAULT_OLLAMA_MODEL]
