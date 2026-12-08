"""Hybrid gate correctness on real ruled-table shapes (interrogate pins).

Adversarial review found three routing defects in the first gate:
small cell-rect tables (4 rects) routed plain and lost all cell text,
per-cell segment grids below the length thresholds lost table structure,
and the borderless ``"text"`` strategy was silently replaced by plain
extraction. Each case below builds a real PDF page and requires the
hybrid output to equal the direct configured-strategy output.
"""

from __future__ import annotations

import pytest

pymupdf = pytest.importorskip("pymupdf")
import pymupdf4llm  # noqa: E402

from core.document_processor import _to_markdown_pages  # noqa: E402

pymupdf4llm.use_layout(False)

KW = {
    "page_chunks": True,
    "extract_words": False,
    "graphics_limit": 5000,
    "fontsize_limit": 3,
    "ignore_code": False,
    "write_images": False,
    "margins": [0, 72, 0, 72],
    "show_progress": False,
}
PROD_STRATEGY = "lines_strict"


def _filler(doc: object, label: str = "Plain filler page.") -> None:
    page = doc.new_page(width=612, height=792)  # type: ignore[attr-defined]
    page.insert_text((100, 120), label, fontsize=12)  # type: ignore[attr-defined]


def _texts(chunks: list[dict]) -> list[str]:
    return [c["text"] for c in chunks]


def _assert_equal(doc: object, pages: list[int], strategy: str) -> None:
    direct = pymupdf4llm.to_markdown(  # type: ignore[attr-defined]
        doc, pages=pages, table_strategy=strategy, **KW
    )
    hybrid = _to_markdown_pages(doc, pages, table_strategy=strategy, **KW)
    assert _texts(hybrid) == _texts(direct)


def test_small_cell_rect_table_not_routed_plain(tmp_path: object) -> None:
    """2x2 cell-rect table: <6 rects must still route strict (text loss pin)."""
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    for r in range(2):
        for c in range(2):
            page.draw_rect(
                (100 + c * 180, 100 + r * 70, 280 + c * 180, 170 + r * 70),
                width=0.8,
            )
            page.insert_text((106 + c * 180, 125 + r * 70), f"LineA{r}{c}", fontsize=11)
            page.insert_text((106 + c * 180, 145 + r * 70), f"LineB{r}{c}", fontsize=11)
    _filler(doc)
    path = str(tmp_path / "cellrects.pdf")  # type: ignore[operator]
    doc.save(path)
    doc.close()
    doc = pymupdf.open(path)
    try:
        _assert_equal(doc, [0, 1], PROD_STRATEGY)
    finally:
        doc.close()


def test_cell_segment_grid_structure_preserved(tmp_path: object) -> None:
    """Per-cell segments (100pt x 18pt) merge into full rules: structure pin."""
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    x0, y0, cw, rh, cols, rows = 100, 100, 100, 18, 3, 4
    for r in range(rows + 1):
        for c in range(cols):
            page.draw_line(
                (x0 + c * cw, y0 + r * rh), (x0 + (c + 1) * cw, y0 + r * rh), width=0.8
            )
    for c in range(cols + 1):
        for r in range(rows):
            page.draw_line(
                (x0 + c * cw, y0 + r * rh), (x0 + c * cw, y0 + (r + 1) * rh), width=0.8
            )
    vals = [
        ["A1", "B1", "C1"],
        ["A2", "B2", "C2"],
        ["A3", "B3", "C3"],
        ["A4", "B4", "C4"],
    ]
    for r in range(rows):
        for c in range(cols):
            page.insert_text(
                (x0 + c * cw + 6, y0 + r * rh + 13), vals[r][c], fontsize=10
            )
    _filler(doc)
    _filler(doc, "Plain page three text.")
    path = str(tmp_path / "cellseg.pdf")  # type: ignore[operator]
    doc.save(path)
    doc.close()
    doc = pymupdf.open(path)
    try:
        _assert_equal(doc, [0, 1, 2], PROD_STRATEGY)
    finally:
        doc.close()


def test_booktabs_rules_route_strict(tmp_path: object) -> None:
    """Booktabs table (long hlines, no verticals) must route strict."""
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    for y in (396, 417, 489, 510, 532):
        page.draw_line((112, y), (502, y), width=0.8)
    for i, s in enumerate(["Metric One", "Metric Two", "Metric Three"]):
        page.insert_text((120, 430 + i * 30), s, fontsize=11)
    _filler(doc)
    path = str(tmp_path / "booktabs.pdf")  # type: ignore[operator]
    doc.save(path)
    doc.close()
    doc = pymupdf.open(path)
    try:
        _assert_equal(doc, [0, 1], PROD_STRATEGY)
    finally:
        doc.close()


def test_duplicate_pages_keep_positions_and_identity(tmp_path: object) -> None:
    """Duplicate page indices: hybrid must keep per-position results.

    The page-keyed merge aliased duplicates to one object and dropped
    the first position's result (interrogate finding). Positional merge
    must match the direct call position by position.
    """
    doc = pymupdf.open()
    _filler(doc, "PAGEZERO text")
    path = str(tmp_path / "dup.pdf")  # type: ignore[operator]
    doc.save(path)
    doc.close()
    doc = pymupdf.open(path)
    try:
        direct = pymupdf4llm.to_markdown(  # type: ignore[attr-defined]
            doc, pages=[0, 0, 0], table_strategy=PROD_STRATEGY, **KW
        )
        hybrid = _to_markdown_pages(doc, [0, 0, 0], table_strategy=PROD_STRATEGY, **KW)
        assert _texts(hybrid) == _texts(direct)
    finally:
        doc.close()


def test_narrow_grid_with_stray_rule_routes_strict(tmp_path: object) -> None:
    """A stray rule far from the table must not poison the grid test.

    The crossing check used the page-wide min/max hline span, so one
    unrelated long rule above a narrow cell grid made every vertical
    fail the span test (interrogate round-2 finding). Per-pair span
    checks keep the grid a candidate.
    """
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    page.draw_line((50, 60), (550, 60), width=0.8)  # stray long rule
    x0, y0, cw, rh, cols, rows = 100, 200, 40, 20, 2, 3
    for r in range(rows + 1):
        for c in range(cols):
            page.draw_line(
                (x0 + c * cw, y0 + r * rh), (x0 + (c + 1) * cw, y0 + r * rh), width=0.8
            )
    for c in range(cols + 1):
        for r in range(rows):
            page.draw_line(
                (x0 + c * cw, y0 + r * rh), (x0 + c * cw, y0 + (r + 1) * rh), width=0.8
            )
    vals = [["A1X", "B1X"], ["A2X", "B2X"], ["A3X", "B3X"]]
    for r in range(rows):
        for c in range(cols):
            page.insert_text(
                (x0 + c * cw + 4, y0 + r * rh + 14), vals[r][c], fontsize=10
            )
    _filler(doc)
    path = str(tmp_path / "stray.pdf")  # type: ignore[operator]
    doc.save(path)
    doc.close()
    doc = pymupdf.open(path)
    try:
        _assert_equal(doc, [0, 1], PROD_STRATEGY)
    finally:
        doc.close()


def test_plain_subcall_failure_falls_back_to_strict(
    monkeypatch: object,
) -> None:
    """A raising plain sub-extraction must degrade to the configured
    strategy for the whole range, not leak into the lines/gl0 retry
    upstream (interrogate round-2 finding)."""
    from types import SimpleNamespace

    from core import document_processor as dp

    page = SimpleNamespace(get_drawings=lambda: [{"items": []}])

    class _Doc:
        def __len__(self) -> int:
            return 3

        def __getitem__(self, idx: int) -> object:
            return page

    calls: list[tuple] = []

    def fake_to_markdown(
        doc: object, *, pages: list, table_strategy: object, **kw: object
    ) -> list:
        calls.append((list(pages), table_strategy))
        if table_strategy is None:
            raise RuntimeError("plain-path boom (graphics_limit exceeded)")
        return [
            {"text": f"p{p}-{table_strategy}", "metadata": {"page": p + 1}}
            for p in pages
        ]

    monkeypatch.setattr("pymupdf4llm.to_markdown", fake_to_markdown)  # type: ignore[attr-defined]
    chunks = dp._to_markdown_pages(_Doc(), [0, 1, 2], table_strategy="lines_strict")
    assert [c["text"] for c in chunks] == [
        "p0-lines_strict",
        "p1-lines_strict",
        "p2-lines_strict",
    ]
    assert calls[-1] == ([0, 1, 2], "lines_strict")


def test_text_strategy_passthrough(tmp_path: object) -> None:
    """Borderless 'text' strategy: hybrid must not replace it with plain."""
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    rows = [
        ("Name", "Age", "City"),
        ("Ann", "30", "Seoul"),
        ("Bob", "25", "Busan"),
        ("Cat", "41", "Incheon"),
    ]
    for i, row in enumerate(rows):
        for c, v in enumerate(row):
            page.insert_text((100 + c * 120, 120 + i * 22), v, fontsize=11)
    _filler(doc)
    path = str(tmp_path / "textstrat.pdf")  # type: ignore[operator]
    doc.save(path)
    doc.close()
    doc = pymupdf.open(path)
    try:
        _assert_equal(doc, [0, 1], "text")
    finally:
        doc.close()
