"""A short cited anchor must drive the on-demand PDF highlight query."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import patch

from common import utils

_CHUNK = (
    "Unrelated opening paragraph about background methods. "
    "CM3 uses causal masking for image tokens in its transformer."
)


def test_short_grounded_span_is_searched_without_leading_chunk_text(
    tmp_path: Path,
) -> None:
    """The PDF search sees only the cited span, not the chunk prefix."""
    queries: list[str] = []

    class FakeTextPage:
        pass

    class FakePage:
        def get_textpage(self) -> FakeTextPage:
            return FakeTextPage()

        def search_for(
            self, query: str, textpage: object = None
        ) -> list[tuple[float, ...]]:
            queries.append(query)
            return []

    class FakePDF:
        def __enter__(self) -> FakePDF:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def __getitem__(self, index: int) -> FakePage:
            return FakePage()

    pdf_path = tmp_path / "short_span.pdf"
    pdf_path.write_bytes(b"%PDF-1.4")
    doc: dict[str, Any] = {
        "page_content": _CHUNK,
        "metadata": {
            "doc_id": "d-short-span",
            "page": 1,
            "file_path": str(pdf_path),
            "grounded_span": "causal masking",
        },
    }

    with patch.object(utils, "open_pdf_document", return_value=FakePDF()):
        utils.extract_annotations_from_docs([doc])

    assert queries == ["causal masking"]
