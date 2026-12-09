import pytest
from langchain_core.documents import Document

from common.utils import (
    finite_coord_value,
    normalize_latex_delimiters,
    replace_file_with_retry,
)
from core.graph.graph_builder import _merge_adjacent_chunks

# --- Test _merge_adjacent_chunks ---


def test_merge_adjacent_chunks_empty():
    assert _merge_adjacent_chunks([]) == []


def test_merge_adjacent_chunks_single():
    doc = Document(
        page_content="Content",
        metadata={"source": "a.pdf", "page": 1, "chunk_index": 0},
    )
    assert _merge_adjacent_chunks([doc])[0].page_content == "Content"


def test_merge_adjacent_chunks_no_consecutive():
    docs = [
        Document(
            page_content="Content 1",
            metadata={"source": "a.pdf", "page": 1, "chunk_index": 0},
        ),
        Document(
            page_content="Content 2",
            metadata={"source": "a.pdf", "page": 3, "chunk_index": 0},
        ),
        Document(
            page_content="Content 3",
            metadata={"source": "b.pdf", "page": 1, "chunk_index": 0},
        ),
    ]
    result = _merge_adjacent_chunks(docs)
    assert len(result) == 3
    # 정렬 순서 확인 (source a -> b, page 1 -> 3)
    assert result[0].page_content == "Content 1"
    assert result[1].page_content == "Content 2"
    assert result[2].page_content == "Content 3"


def test_merge_adjacent_chunks_simple_consecutive():
    docs = [
        Document(
            page_content="Part 1.",
            metadata={
                "source": "a.pdf",
                "page": 1,
                "chunk_index": 0,
                "current_section": "Sec1",
                "start_index": 0,
                "end_index": 10,
            },
        ),
        Document(
            page_content="Part 2.",
            metadata={
                "source": "a.pdf",
                "page": 1,
                "chunk_index": 1,
                "current_section": "Sec1",
                "start_index": 15,
                "end_index": 25,
            },
        ),
        Document(
            page_content="Part 3.",
            metadata={
                "source": "a.pdf",
                "page": 1,
                "chunk_index": 2,
                "current_section": "Sec1",
                "start_index": 30,
                "end_index": 40,
            },
        ),
    ]
    result = _merge_adjacent_chunks(docs)
    assert len(result) == 1
    # \n\n 구분자 확인
    assert result[0].page_content == "Part 1.\n\nPart 2.\n\nPart 3."
    assert result[0].metadata["end_index"] == 40


# --- Test normalize_latex_delimiters ---
def test_normalize_latex_delimiters():
    # \( \) -> $ $
    assert normalize_latex_delimiters(r"Text \(x^2\) text") == "Text $x^2$ text"
    # \[ \] -> $$ $$
    assert normalize_latex_delimiters(r"\[y = ax + b\]") == "$$y = ax + b$$"
    # 중복 방지
    assert normalize_latex_delimiters("$x$") == "$x$"


def test_normalize_latex_preserves_fenced_code_block():
    result = normalize_latex_delimiters("```\n\\[x^2\\]\n```")
    assert "$$" not in result
    assert "\\[x^2\\]" in result


def test_normalize_latex_preserves_inline_code():
    result = normalize_latex_delimiters("inline `\\(a\\)` text")
    assert "\\(a\\)" in result
    assert "$" not in result


def test_normalize_latex_converts_outside_code():
    result = normalize_latex_delimiters("before \\[y=ax\\] after")
    assert "$$y=ax$$" in result


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (3, 3.0),
        (2.5, 2.5),
        (-1.5, -1.5),
        (10**18, float(10**18)),
        (True, None),
        ("3", None),
        (None, None),
        (10**19, None),
        (float("inf"), None),
        (float("nan"), None),
        ([1.0], None),
    ],
)
def test_finite_coord_value(value, expected):
    assert finite_coord_value(value) == expected


def test_replace_file_with_retry_replaces_and_cleans_temp(tmp_path):
    target = tmp_path / "doc.pdf"
    target.write_bytes(b"old")
    tmp = tmp_path / "doc.pdf.tmp"
    tmp.write_bytes(b"new")

    replace_file_with_retry(tmp, target)

    assert target.read_bytes() == b"new"
    assert not tmp.exists()
