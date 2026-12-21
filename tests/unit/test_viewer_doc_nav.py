"""In-document navigation (viewer TOC + search) tests.

Covers the pure readers (_get_pdf_toc / _search_pdf_query) against a real
generated PDF with an outline, and the render wiring (_render_doc_toc /
_render_doc_search) with a mocked streamlit: jump buttons must route through
the single navigate_to_page path, search results must be stored under a
file_hash guard, and both must degrade silently on missing data.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from core.session import SessionManager

_TEXTS = ["alpha beta gamma", "delta epsilon", "alpha zeta"]


def _make_toc_pdf(tmp_path) -> str:
    """3-page PDF with the word 'alpha' on pages 1 and 3 and a 2-level TOC."""
    import pymupdf as fitz

    doc = fitz.open()
    for text in _TEXTS:
        page = doc.new_page()
        page.insert_text((72, 72), text)
    doc.set_toc([[1, "First Chapter", 1], [2, "Sub Section", 2]])
    path = str(tmp_path / "doc.pdf")
    doc.save(path)
    doc.close()
    return path


def _state(file_hash: str = "h1", total_pages: int = 3) -> dict:
    return {
        "pdf_path": "/tmp/x.pdf",
        "file_hash": file_hash,
        "total_pages": total_pages,
        "current_page": 1,
    }


# --- Pure readers ---------------------------------------------------------


def test_get_pdf_toc_reads_outline(tmp_path):
    import ui.components.viewer as viewer_mod

    toc = viewer_mod._get_pdf_toc(_make_toc_pdf(tmp_path))
    assert toc == [(1, "First Chapter", 1), (2, "Sub Section", 2)]


def test_get_pdf_toc_missing_file_is_empty(tmp_path):
    import ui.components.viewer as viewer_mod

    assert viewer_mod._get_pdf_toc(str(tmp_path / "nope.pdf")) == []
    assert viewer_mod._get_pdf_toc("") == []


def test_search_pdf_query_finds_pages_and_counts(tmp_path):
    import ui.components.viewer as viewer_mod

    results = viewer_mod._search_pdf_query(_make_toc_pdf(tmp_path), "alpha")
    assert results == [(1, 1), (3, 1)]


def test_search_pdf_query_guards(tmp_path):
    import ui.components.viewer as viewer_mod

    path = _make_toc_pdf(tmp_path)
    assert viewer_mod._search_pdf_query(path, "zzz-no-such-term") == []
    assert viewer_mod._search_pdf_query(path, "") == []
    assert viewer_mod._search_pdf_query(str(tmp_path / "nope.pdf"), "alpha") == []


# --- TOC rendering --------------------------------------------------------


def test_render_doc_toc_renders_unique_jump_buttons():
    import ui.components.viewer as viewer_mod

    st_mock = MagicMock()
    toc = [(1, "Chapter One", 1), (2, "Section A", 3)]
    with (
        patch.object(viewer_mod, "st", st_mock),
        patch.object(viewer_mod, "_get_pdf_toc", return_value=toc),
    ):
        viewer_mod._render_doc_toc(_state(total_pages=5))

    assert st_mock.expander.call_count == 0, "TOC tab is already a disclosure"
    captions = [str(c.args[0]) for c in st_mock.caption.call_args_list]
    assert any("2" in c for c in captions), "entry count caption missing"
    buttons = [
        b
        for b in st_mock.button.call_args_list
        if b.kwargs.get("on_click") is viewer_mod.navigate_to_page
    ]
    assert [b.kwargs["args"] for b in buttons] == [(1,), (3,)]
    keys = [b.kwargs["key"] for b in buttons]
    assert len(set(keys)) == len(keys), "TOC button keys must be unique"


def test_render_doc_toc_without_outline_shows_empty_caption():
    import ui.components.viewer as viewer_mod

    st_mock = MagicMock()
    with (
        patch.object(viewer_mod, "st", st_mock),
        patch.object(viewer_mod, "_get_pdf_toc", return_value=[]),
    ):
        viewer_mod._render_doc_toc(_state())
    assert st_mock.button.call_count == 0
    assert st_mock.container.call_count == 0
    assert st_mock.caption.call_count == 1


def test_render_doc_nav_is_a_popover_with_toc_and_search_tabs():
    import ui.components.viewer as viewer_mod

    st_mock = MagicMock()
    st_mock.tabs.return_value = [MagicMock(), MagicMock()]
    with (
        patch.object(viewer_mod, "st", st_mock),
        patch.object(viewer_mod, "_render_doc_toc") as toc,
        patch.object(viewer_mod, "_render_doc_search") as search,
    ):
        viewer_mod._render_doc_nav(_state())
    st_mock.popover.assert_called_once()
    assert st_mock.popover.call_args.kwargs.get("width") == "stretch"
    st_mock.tabs.assert_called_once()
    toc.assert_called_once()
    search.assert_called_once()


def test_render_doc_nav_without_state_renders_nothing():
    import ui.components.viewer as viewer_mod

    st_mock = MagicMock()
    with patch.object(viewer_mod, "st", st_mock):
        viewer_mod._render_doc_nav(None)
    assert st_mock.popover.call_count == 0


def test_controls_bar_is_the_last_thing_rendered_in_pdf_area():
    """CSS 계약: 컨트롤 바가 컬럼의 마지막 자식이어야 sticky 하단 고정이 동작한다."""
    import inspect

    import ui.components.viewer as viewer_mod

    source = inspect.getsource(viewer_mod.render_pdf_area)
    assert "render_pdf_controls(state[" in source
    assert "_render_doc_toc(" not in source
    assert "_render_doc_search(" not in source
    assert source.rindex("render_pdf_controls(") > source.rindex("render_pdf_viewer(")


def test_render_doc_toc_clamps_pages_and_truncates():
    import ui.components.viewer as viewer_mod

    st_mock = MagicMock()
    toc = [(1, f"Chapter {i}", 999) for i in range(160)]
    with (
        patch.object(viewer_mod, "st", st_mock),
        patch.object(viewer_mod, "_get_pdf_toc", return_value=toc),
    ):
        viewer_mod._render_doc_toc(_state(total_pages=10))

    buttons = [
        b
        for b in st_mock.button.call_args_list
        if b.kwargs.get("on_click") is viewer_mod.navigate_to_page
    ]
    assert len(buttons) == viewer_mod._TOC_MAX_ROWS
    assert {b.kwargs["args"][0] for b in buttons} == {10}
    captions = [str(c.args[0]) for c in st_mock.caption.call_args_list]
    assert any("160" in c for c in captions), "truncation caption missing"
    # Layout pin: the entry list lives in a fixed-height scrollable container
    # so a long TOC cannot push the viewer column past the viewport.
    heights = [c.kwargs.get("height") for c in st_mock.container.call_args_list]
    assert viewer_mod._TOC_LIST_HEIGHT in heights


# --- Search rendering -----------------------------------------------------


def test_render_doc_search_stores_results_and_renders_jumps():
    import ui.components.viewer as viewer_mod

    sid = "viewer-search-sid"
    SessionManager.set_session_id(sid)
    SessionManager.init_session(sid)
    st_mock = MagicMock()
    st_mock.text_input.return_value = "alpha"
    st_mock.button.return_value = True
    with (
        patch.object(viewer_mod, "st", st_mock),
        patch.object(
            viewer_mod, "_search_pdf_query", return_value=[(1, 2), (3, 1)]
        ) as search,
    ):
        viewer_mod._render_doc_search(_state())

    search.assert_called_once_with("/tmp/x.pdf", "alpha")
    stored = SessionManager.get("pdf_search_results", session_id=sid)
    assert [(int(p), int(c)) for p, c in stored] == [(1, 2), (3, 1)]
    assert SessionManager.get("pdf_search_query", session_id=sid) == "alpha"
    assert SessionManager.get("pdf_search_file_hash", session_id=sid) == "h1"
    captions = [str(c.args[0]) for c in st_mock.caption.call_args_list]
    assert any("alpha" in c for c in captions), "summary caption missing"
    jumps = [
        b
        for b in st_mock.button.call_args_list
        if b.kwargs.get("on_click") is viewer_mod.navigate_to_page
    ]
    assert [b.kwargs["args"] for b in jumps] == [(1,), (3,)]
    # Layout pin: the result list lives in a fixed-height scrollable container.
    heights = [c.kwargs.get("height") for c in st_mock.container.call_args_list]
    assert viewer_mod._SEARCH_LIST_HEIGHT in heights


def test_render_doc_search_empty_query_clears_stored_results():
    import ui.components.viewer as viewer_mod

    sid = "viewer-search-clear-sid"
    SessionManager.set_session_id(sid)
    SessionManager.init_session(sid)
    SessionManager.set(
        session_id=sid,
        pdf_search_results=[(1, 1)],
        pdf_search_query="alpha",
        pdf_search_file_hash="h1",
    )
    st_mock = MagicMock()
    st_mock.text_input.return_value = "   "
    st_mock.button.return_value = True
    with patch.object(viewer_mod, "st", st_mock):
        viewer_mod._render_doc_search(_state())
    assert SessionManager.get("pdf_search_results", session_id=sid) in ([], None)
    assert not SessionManager.get("pdf_search_query", session_id=sid)


def test_render_doc_search_ignores_results_of_other_document():
    import ui.components.viewer as viewer_mod

    sid = "viewer-search-stale-sid"
    SessionManager.set_session_id(sid)
    SessionManager.init_session(sid)
    SessionManager.set(
        session_id=sid,
        pdf_search_results=[(9, 9)],
        pdf_search_query="old",
        pdf_search_file_hash="other-hash",
    )
    st_mock = MagicMock()
    st_mock.text_input.return_value = ""
    st_mock.button.return_value = False
    with patch.object(viewer_mod, "st", st_mock):
        viewer_mod._render_doc_search(_state())
    assert st_mock.caption.call_count == 0
    jumps = [
        b
        for b in st_mock.button.call_args_list
        if b.kwargs.get("on_click") is viewer_mod.navigate_to_page
    ]
    assert jumps == []
