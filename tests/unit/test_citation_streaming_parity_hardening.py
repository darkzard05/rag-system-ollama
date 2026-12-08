"""Streamed citations must match the final mapping for every emitted shape.

Pins defects proven against ``_generate_pass`` and the broken-JSON recovery:
a huge digit-string ``doc_id`` crashing integer conversion, an out-of-range
id poisoning the 1-based decision for valid ids, alias/mapping numeric ids
streamed under a different mapping than the final one, a duplicate root
``citations`` key emitting the first array mid-stream while whole-buffer
parsing chooses the last, duplicate element keys recovered first-wins
instead of last-wins, and recovery losing mapping/alias elements.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document

import core.graph._generate as gen
from core.graph._graph_core import _recover_citations
from core.graph._partial_citations import PartialCitationScanner


class _FakeChunk:
    response_metadata: dict[str, Any] = {}

    def __init__(self, content: str) -> None:
        self.content = content


def _make_llm(tokens: list[str]) -> MagicMock:
    chunks = [_FakeChunk(t) for t in tokens]

    async def _astream(_messages: Any, config: Any = None) -> Any:
        for chunk in chunks:
            yield chunk

    llm = MagicMock()
    llm.bind.return_value.astream = _astream
    del llm._convert_chunk_to_thought_and_content
    return llm


def _split(text: str, n: int) -> list[str]:
    return [text[i : i + n] for i in range(0, len(text), n)]


async def _aenter(*args: Any, **kwargs: Any) -> Any:
    return None


async def _aexit(*args: Any, **kwargs: Any) -> Any:
    return False


def _doc(sid: str) -> Document:
    return Document(
        page_content=f"content {sid} alpha beta", metadata={"doc_id": sid, "page": 1}
    )


async def _run_pass(
    payload: str, docs: list[Document], step: int = 7
) -> tuple[list[str], list[str]]:
    events: list[tuple[str, dict[str, Any]]] = []

    async def _capture(name: str, data: dict[str, Any], **kw: Any) -> None:
        events.append((name, data))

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
        await gen._generate_pass(
            llm=_make_llm(_split(payload, step)),
            sys_msg=MagicMock(),
            human_msg=MagicMock(),
            prompt_version="v1",
            config={},
            writer=object(),
            attempt=1,
            docs=docs,
        )
    streamed = [
        o["doc_id"] for n, d in events if n == "citations_add" for o in d["items"]
    ]
    finals = [d for n, d in events if n == "citations"]
    final_ids = [c["doc_id"] for c in finals[-1]["citations"]] if finals else []
    return streamed, final_ids


@pytest.mark.asyncio
async def test_huge_digit_string_doc_id_drops_without_crashing() -> None:
    huge = "9" * 5000
    payload = (
        '{"final_answer":"ans","citations":[{"doc_id":"'
        + huge
        + '","anchor":"alpha"}],"confidence":0.9}'
    )

    streamed, final_ids = await _run_pass(payload, [_doc("docA"), _doc("docB")])

    assert streamed == []
    assert final_ids == []


@pytest.mark.asyncio
async def test_huge_unquoted_doc_id_drops_without_crashing() -> None:
    huge = "9" * 5000
    payload = (
        '{"final_answer":"ans","citations":[{"doc_id":'
        + huge
        + ',"anchor":"alpha"}],"confidence":0.9}'
    )

    streamed, final_ids = await _run_pass(payload, [_doc("docA"), _doc("docB")])

    assert streamed == []
    assert final_ids == []


@pytest.mark.asyncio
async def test_out_of_range_id_does_not_poison_one_based_decision() -> None:
    docs = [_doc(f"doc{i}") for i in range(5)]
    payload = (
        '{"final_answer":"ans","citations":['
        '{"doc_id":1,"anchor":"alpha"},{"doc_id":2,"anchor":"alpha"},'
        '{"doc_id":999,"anchor":"alpha"}],"confidence":0.9}'
    )

    streamed, final_ids = await _run_pass(payload, docs)

    assert final_ids == ["doc0", "doc1"]
    assert streamed == final_ids


@pytest.mark.asyncio
async def test_streamed_alias_numeric_ids_match_final_mapping() -> None:
    docs = [_doc("docA"), _doc("docB"), _doc("docC")]
    payload = (
        '{"final_answer":"ans","citations":'
        '[{"id":1,"anchor":"alpha"},{"id":2,"anchor":"alpha"}],'
        '"confidence":0.9}'
    )

    streamed, final_ids = await _run_pass(payload, docs)

    assert final_ids == ["docA", "docB"]
    assert streamed == final_ids


@pytest.mark.asyncio
async def test_streamed_mapping_numeric_ids_match_final_mapping() -> None:
    docs = [_doc("docA"), _doc("docB"), _doc("docC")]
    payload = (
        '{"final_answer":"ans","citations":'
        '[{"doc:1":"alpha"},{"doc:2":"alpha"}],'
        '"confidence":0.9}'
    )

    streamed, final_ids = await _run_pass(payload, docs)

    assert final_ids == ["docA", "docB"]
    assert streamed == final_ids


@pytest.mark.asyncio
async def test_duplicate_root_key_last_array_wins_mid_stream() -> None:
    docs = [_doc("docA"), _doc("docB"), _doc("docC")]
    payload = (
        '{"citations":[{"doc_id":"docA","anchor":"alpha"}],'
        '"citations":[{"doc_id":"docB","anchor":"alpha"}],'
        '"final_answer":"ans","confidence":0.9}'
    )

    streamed, final_ids = await _run_pass(payload, docs, step=1)

    assert final_ids == ["docB"]
    assert streamed
    assert streamed[-1] == "docB"


def test_scanner_reemits_second_duplicate_key_from_index_zero() -> None:
    payload = (
        '{"citations":[{"doc_id":"docA","anchor":"alpha"}],'
        '"citations":[{"doc_id":"docB","anchor":"alpha"}],'
        '"final_answer":"ans","confidence":0.9}'
    )
    scanner = PartialCitationScanner()
    emitted: list[tuple[int, str]] = []
    for i in range(len(payload)):
        for index, obj in scanner.feed(payload[: i + 1]):
            emitted.append((index, str(obj.get("doc_id"))))

    assert emitted[-1] == (0, "docB")


def test_recovery_duplicate_element_key_takes_last_value() -> None:
    valid = '{"citations":[{"doc_id":"docA","doc_id":"docB","anchor":"alpha"}]}'
    broken = valid[:-1] + ", BROKEN}"

    assert [c.get("doc_id") for c in _recover_citations(broken)] == ["docB"]


def test_recovery_keeps_mapping_element_beside_doc_id_element() -> None:
    blob = (
        '{"final_answer":"ok","citations":'
        '[{"doc_id":"docA","anchor":"x"},{"doc:docB":"alpha"}], BROKEN}'
    )

    assert [c.get("doc_id") for c in _recover_citations(blob)] == ["docA", "docB"]


def test_recovery_keeps_alias_only_elements() -> None:
    blob = '{"final_answer":"ok","citations":[{"id":"docA","anchor":"x"}], BROKEN}'

    assert [c.get("doc_id") for c in _recover_citations(blob)] == ["docA"]
