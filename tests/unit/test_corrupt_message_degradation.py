"""Corrupt persisted payloads degrade to empty instead of crashing renders.

``render_message``/``_draw_streaming_message`` declare that corrupt persisted
payloads degrade to empty, but the contract was only implemented for list
fields until ``7b60da8`` extended it to metrics/content/thought — and that
fix was verified with a manual interrogate probe, not a committed test. A
non-dict ``metrics`` crashed ``_final_status_line``'s ``.get`` (killing the
whole run with a traceback) and non-str ``content``/``thought`` crashed the
streaming draw's ``.replace``/``.strip``.

This file pins both crash sites: a future raw ``.get``/``.replace``/``.strip``
on a persisted payload field fails here instead of in production.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest

from ui.components.chat import _draw_streaming_message, _final_status_line

_STEPS = ["관련 지식 검색 중...", "답변 설계 및 생성 중..."]


@pytest.mark.parametrize("corrupt_metrics", ["bad", 5, [1, 2], ("x",), object()])
def test_final_status_line_corrupt_metrics_degrades_to_empty(
    corrupt_metrics: object,
) -> None:
    """Corrupt metrics must behave exactly like an empty metrics dict."""
    line = _final_status_line(_STEPS, [], corrupt_metrics)
    assert isinstance(line, str)
    assert line == _final_status_line(_STEPS, [], {})


@pytest.mark.parametrize(
    "corrupt_payload",
    [
        {"content": 5, "thought": 7},
        {"content": ["a"], "thought": None},
        {"content": None, "thought": {"nested": "dict"}},
        {"content": object(), "thought": "ok"},
    ],
)
def test_draw_streaming_message_corrupt_content_thought_degrades(
    corrupt_payload: dict,
) -> None:
    """A corrupt streaming snapshot must render, not raise at .replace/.strip."""
    msg = {"role": "assistant", "msg_id": "m1", **corrupt_payload}
    with patch("ui.components.chat.st"):
        # Must not raise; corrupt content degrades to the stopped placeholder.
        _draw_streaming_message(msg, "corrupt-degrade-sid")
