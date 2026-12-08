"""``ANALYSIS_PROTOCOL`` fallback semantics (interrogate round-3 pin).

Matrix contract: missing key, null, empty string, and whitespace-only
values all count as "no dedicated protocol" and fall back to
``TOKEN_ESTIMATION_PROXY``; a non-empty value (even one padded with
spaces) is used verbatim. Previously ``""``/null fell back but a
whitespace-only value passed through as the whole protocol.
"""

from __future__ import annotations

import pytest

from common.config import _resolve_analysis_protocol


def test_missing_key_falls_back() -> None:
    assert _resolve_analysis_protocol({"token_estimation_proxy": "PROXY"}) == "PROXY"


@pytest.mark.parametrize("blank", ["", "   ", "\n", None])
def test_blank_values_fall_back(blank: object) -> None:
    prompts = {"token_estimation_proxy": "PROXY", "analysis_protocol": blank}
    assert _resolve_analysis_protocol(prompts) == "PROXY"


def test_distinct_value_used_verbatim() -> None:
    prompts = {"token_estimation_proxy": "PROXY", "analysis_protocol": " REAL "}
    assert _resolve_analysis_protocol(prompts) == " REAL "


def test_both_missing_stays_empty() -> None:
    assert _resolve_analysis_protocol({}) == ""


def test_non_string_value_falls_back() -> None:
    prompts = {"token_estimation_proxy": "PROXY", "analysis_protocol": 42}
    assert _resolve_analysis_protocol(prompts) == "PROXY"
