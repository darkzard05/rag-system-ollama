"""Regressions for the partial-citation scanner and config boundary."""

from __future__ import annotations

import pytest

from core.graph._partial_citations import PartialCitationScanner


def test_scanner_ignores_fake_citations_key_inside_answer_text() -> None:
    """Unescaped answer text must not lock the scanner onto a fake array."""
    stream = (
        '{"final_answer": "See "citations" '
        '[{"doc_id": "fake", "anchor": "x"}] here", '
        '"citations": [{"doc_id": "real1", "anchor": "grounded"}]}'
    )
    scanner = PartialCitationScanner()
    accumulated = ""
    emitted: list[dict[str, object]] = []
    for start in range(0, len(stream), 7):
        accumulated += stream[start : start + 7]
        emitted.extend(obj for _, obj in scanner.feed(accumulated))

    assert any(obj.get("doc_id") == "real1" for obj in emitted)
    assert not any(obj.get("doc_id") == "fake" for obj in emitted)


def test_onnx_thread_config_is_parsed_and_bounded() -> None:
    """YAML/env values cross the config boundary as a bounded positive int."""
    from common.config import _bounded_positive_int

    assert _bounded_positive_int("8", name="THREADS", config_key="threads") == 8
    assert _bounded_positive_int(8, name="THREADS", config_key="threads") == 8
    with pytest.raises(ValueError, match="THREADS"):
        _bounded_positive_int("not-a-number", name="THREADS", config_key="threads")
    with pytest.raises(ValueError, match="THREADS"):
        _bounded_positive_int(100000, name="THREADS", config_key="threads")
