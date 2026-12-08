"""Hybrid table extraction contract for ``load_pdf_docs``.

``find_tables`` dominates PDF extraction (~250ms/page) but only pages with
ruling lines can yield markdown tables. Pages without table-like vector
graphics are extracted with ``table_strategy=None`` (identical text on
pages where the strict strategy detects no table); candidate pages keep
the configured strict strategy. Any doubt (scan failure, short return)
falls back to the single configured-strategy call.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from core import document_processor as dp


def _pt(x: float, y: float) -> SimpleNamespace:
    return SimpleNamespace(x=x, y=y)


def _page_with_hlines(count: int, width: float = 300.0) -> SimpleNamespace:
    items = [
        ("l", _pt(100.0, 100.0 + i * 20), _pt(100.0 + width, 100.0 + i * 20))
        for i in range(count)
    ]
    return SimpleNamespace(get_drawings=lambda: [{"items": items}])


def _plain_page() -> SimpleNamespace:
    return SimpleNamespace(get_drawings=lambda: [{"items": []}])


class _FakeDoc:
    def __init__(self, pages: list[Any]) -> None:
        self._pages = pages

    def __len__(self) -> int:
        return len(self._pages)

    def __getitem__(self, idx: int) -> Any:
        return self._pages[idx]


class _Recorder:
    def __init__(self, short: bool = False) -> None:
        self.calls: list[dict[str, Any]] = []
        self.short = short

    def __call__(self, doc: Any, **kwargs: Any) -> list[dict[str, Any]]:
        self.calls.append(kwargs)
        pages = kwargs.get("pages") or list(range(len(doc)))
        if self.short:
            pages = pages[:-1]
        strategy = kwargs.get("table_strategy")
        tag = "strict" if strategy else "plain"
        return [{"text": f"p{p}-{tag}", "metadata": {"page": p + 1}} for p in pages]


@pytest.fixture
def recorder(monkeypatch: pytest.MonkeyPatch) -> _Recorder:
    rec = _Recorder()
    monkeypatch.setattr("pymupdf4llm.to_markdown", rec)
    return rec


def test_no_candidates_single_plain_call(recorder: _Recorder) -> None:
    doc = _FakeDoc([_plain_page(), _plain_page(), _plain_page()])
    chunks = dp._to_markdown_pages(doc, [0, 1, 2], table_strategy="lines_strict")
    assert [c["text"] for c in chunks] == ["p0-plain", "p1-plain", "p2-plain"]
    assert len(recorder.calls) == 1
    assert recorder.calls[0].get("table_strategy") in (None, "")


def test_candidates_extracted_strict_and_merged_in_order(recorder: _Recorder) -> None:
    doc = _FakeDoc([_plain_page(), _page_with_hlines(4), _plain_page()])
    chunks = dp._to_markdown_pages(doc, [0, 1, 2], table_strategy="lines_strict")
    assert [c["text"] for c in chunks] == ["p0-plain", "p1-strict", "p2-plain"]
    assert len(recorder.calls) == 2
    strategies = [c.get("table_strategy") for c in recorder.calls]
    assert "lines_strict" in strategies
    assert None in strategies or "" in strategies


def test_falsy_strategy_passthrough_single_call(recorder: _Recorder) -> None:
    doc = _FakeDoc([_page_with_hlines(9), _page_with_hlines(9)])
    chunks = dp._to_markdown_pages(doc, [0, 1], table_strategy=None)
    assert [c["text"] for c in chunks] == ["p0-plain", "p1-plain"]
    assert len(recorder.calls) == 1


def test_single_page_passthrough(recorder: _Recorder) -> None:
    doc = _FakeDoc([_page_with_hlines(9)])
    chunks = dp._to_markdown_pages(doc, [0], table_strategy="lines_strict")
    assert [c["text"] for c in chunks] == ["p0-strict"]
    assert len(recorder.calls) == 1
    assert recorder.calls[0].get("table_strategy") == "lines_strict"


def test_short_return_falls_back_to_single_strict_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rec = _Recorder(short=True)
    monkeypatch.setattr("pymupdf4llm.to_markdown", rec)
    doc = _FakeDoc([_plain_page(), _page_with_hlines(4), _plain_page()])
    chunks = dp._to_markdown_pages(doc, [0, 1, 2], table_strategy="lines_strict")
    # Fallback re-runs one strict extraction for the full range; the fake
    # stays short, so only the call pattern is asserted here.
    assert rec.calls[-1].get("table_strategy") == "lines_strict"
    assert rec.calls[-1].get("pages") == [0, 1, 2]
    assert chunks


def test_scan_failure_falls_back_to_strict(recorder: _Recorder) -> None:
    def boom() -> Any:
        raise RuntimeError("drawings unavailable")

    bad = SimpleNamespace(get_drawings=boom)
    doc = _FakeDoc([bad, _plain_page()])
    chunks = dp._to_markdown_pages(doc, [0, 1], table_strategy="lines_strict")
    assert [c["text"] for c in chunks] == ["p0-strict", "p1-strict"]
    assert len(recorder.calls) == 1
