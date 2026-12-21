"""Generation-knob runtime settings (settings modal <-> common.config).

temperature / max-tokens / thinking are RuntimeSettings owned by the settings
modal. These tests pin the numeric coercion that keeps ``int(CONST)`` call
sites and plain-int module patches working, the commit/reset wiring in the
sidebar, and the construction-time resolution in the model loader.
"""

from __future__ import annotations

import inspect

import pytest

from common.config import OLLAMA_NUM_PREDICT, OLLAMA_TEMPERATURE, OLLAMA_THINKING
from common.runtime_settings import RuntimeSetting


def test_numeric_conversion_tracks_live_value():
    default_predict = OLLAMA_NUM_PREDICT.get()
    try:
        OLLAMA_NUM_PREDICT.set(2048)
        OLLAMA_TEMPERATURE.set(0.7)
        OLLAMA_THINKING.set(False)
        assert int(OLLAMA_NUM_PREDICT) == 2048
        assert float(OLLAMA_TEMPERATURE) == 0.7
        assert bool(OLLAMA_THINKING) is False
    finally:
        OLLAMA_NUM_PREDICT.reset()
        OLLAMA_TEMPERATURE.reset()
        OLLAMA_THINKING.reset()
    assert int(OLLAMA_NUM_PREDICT) == default_predict


def test_set_coerces_slider_float_for_int_setting():
    default = OLLAMA_NUM_PREDICT.get()
    try:
        # st.slider hands back floats; RuntimeSetting.set must coerce to the
        # default's type so the Ollama options payload stays an int.
        OLLAMA_NUM_PREDICT.set(4096.0)
        assert OLLAMA_NUM_PREDICT.get() == 4096
        assert isinstance(OLLAMA_NUM_PREDICT.get(), int)
    finally:
        OLLAMA_NUM_PREDICT.reset()
    assert OLLAMA_NUM_PREDICT.get() == default


def test_runtime_setting_choices_still_enforced():
    setting = RuntimeSetting("test_choices", "auto", choices=("auto", "manual"))
    setting.set("manual")
    assert setting.get() == "manual"
    with pytest.raises(ValueError, match="must be one of"):
        setting.set("bogus")
    setting.reset()


def test_apply_settings_draft_commits_generation_params():
    import ui.components.sidebar as sidebar_mod

    src = inspect.getsource(sidebar_mod._apply_settings_draft)
    assert "OLLAMA_TEMPERATURE.set(" in src
    assert "OLLAMA_NUM_PREDICT.set(" in src
    assert "OLLAMA_THINKING.set(" in src


def test_reset_runtime_settings_covers_generation_params():
    import ui.components.sidebar as sidebar_mod

    src = inspect.getsource(sidebar_mod._reset_runtime_settings)
    assert "OLLAMA_TEMPERATURE" in src
    assert "OLLAMA_NUM_PREDICT" in src
    assert "OLLAMA_THINKING" in src


def test_model_loader_resolves_generation_params_at_construction():
    import core._loaders as loaders_mod

    src = inspect.getsource(loaders_mod)
    assert "num_predict=OLLAMA_NUM_PREDICT.get()" in src
    assert "temperature=OLLAMA_TEMPERATURE.get()" in src
    assert "reasoning=OLLAMA_THINKING.get()" in src


def test_generate_binds_plain_float_temperature():
    import core.graph._generate as ggen
    from core._loaders import generation_options

    # Wiring: generate resolves the live RuntimeSetting at bind time and hands
    # it to the single options owner (bind_inference/generation_options).
    src = inspect.getsource(ggen)
    assert "temperature=float(OLLAMA_TEMPERATURE)" in src
    # Behavior: a RuntimeSetting proxy must not reach the wire — the options
    # payload carries a plain float (pydantic-backed ChatOllama fields reject
    # proxies and Ollama needs a plain number).
    OLLAMA_TEMPERATURE.set(0.7)
    try:
        opts = generation_options(num_predict=256, temperature=OLLAMA_TEMPERATURE)
        assert type(opts["temperature"]) is float
        assert opts["temperature"] == 0.7
    finally:
        OLLAMA_TEMPERATURE.reset()


def test_slider_default_snaps_and_clamps():
    import ui.components.sidebar as sidebar_mod

    snap = sidebar_mod._slider_default
    assert snap(0.13, 0.0, 2.0, 0.05) == 0.15
    assert snap(3.0, 0.0, 2.0, 0.05) == 2.0
    assert snap(100.0, 256.0, 16384.0, 256.0) == 256.0
    assert snap(4096.0, 256.0, 16384.0, 256.0) == 4096.0
