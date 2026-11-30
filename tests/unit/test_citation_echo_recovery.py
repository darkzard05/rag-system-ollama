"""An echoed schema key in final_answer must not replace the real citation."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document

import core.graph._generate as gen
from core.graph._graph_core import _recover_citations

_PAYLOAD = (
    '{"final_answer": "See "doc_id": "ECHOED-FAKE" in the appendix."", '
    '"citations": [{"doc_id": "real-doc-id", "anchor": "real anchor"}]}'
)


class _FakeChunk:
    response_metadata: dict[str, Any] = {}

    def __init__(self, content: str) -> None:
        self.content = content


def _make_llm() -> MagicMock:
    async def _astream(_messages: Any, config: Any = None) -> Any:
        yield _FakeChunk(_PAYLOAD)

    llm = MagicMock()
    llm.bind.return_value.astream = _astream
    del llm._convert_chunk_to_thought_and_content
    return llm


async def _aenter(*args: Any, **kwargs: Any) -> Any:
    return None


async def _aexit(*args: Any, **kwargs: Any) -> Any:
    return False


def test_recover_skips_echoed_doc_id_key() -> None:
    assert _recover_citations(_PAYLOAD) == [
        {"doc_id": "real-doc-id", "anchor": "real anchor"}
    ]


@pytest.mark.asyncio
async def test_generate_pass_keeps_real_citation_after_echo() -> None:
    events: list[tuple[str, dict[str, Any]]] = []

    async def _capture(name: str, data: dict[str, Any], **kw: Any) -> None:
        events.append((name, data))

    docs = [
        Document(page_content="real anchor body", metadata={"doc_id": "real-doc-id"})
    ]
    with (
        patch.object(gen, "get_resource_manager") as rm,
        patch.object(gen.ModelManager, "inference_session") as sess,
        patch.object(gen, "_dispatch_event", _capture),
    ):
        sess.return_value.__aenter__ = _aenter
        sess.return_value.__aexit__ = _aexit
        coord = rm.return_value
        coord.use_llm.return_value.__aenter__ = _aenter
        coord.use_llm.return_value.__aexit__ = _aexit
        result = await gen._generate_pass(
            llm=_make_llm(),
            sys_msg=MagicMock(),
            human_msg=MagicMock(),
            prompt_version="v1",
            config={},
            writer=object(),
            attempt=1,
            docs=docs,
        )

    final_cites = [d["citations"] for n, d in events if n == "citations"]
    assert final_cites
    assert [c["doc_id"] for c in final_cites[-1]] == ["real-doc-id"]
    assert [c.doc_id for c in result["parsed_answer"].citations] == ["real-doc-id"]
