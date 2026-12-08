"""Downstream query failures must map to the JSON 500 shape.

Behavior under test: any exception escaping rag_sys.aquery (not just
RuntimeError/ValueError/KeyError/PDFProcessingError) becomes
HTTPException(500, "질의 처리 중 오류가 발생했습니다.") instead of a
bare plaintext Internal Server Error.
"""

import sys

import pytest
from fastapi import HTTPException

import api._deps as deps
from api.routes_chat import query_rag
from api.schemas import QueryRequest
from core.session import SessionManager

SID = "query-error-mapping-sid"


@pytest.fixture(autouse=True)
def _cleanup_query_state():
    yield
    with deps._owners_lock:
        deps._session_owners.pop(SID, None)
    SessionManager.reset()


@pytest.mark.parametrize(
    "exc", [TypeError("boom"), OSError("disk gone"), AttributeError("nope")]
)
async def test_query_downstream_errors_map_to_json_500(monkeypatch, exc):
    SessionManager.reset()
    SessionManager.init_session(SID)
    SessionManager.set("last_uploaded_file_name", "doc.pdf", session_id=SID)
    with deps._owners_lock:
        deps._session_owners[SID] = ("u1", 9999999999.0)

    class _BoomRag:
        def __init__(self, session_id: str) -> None:
            self.session_id = session_id

        async def aquery(self, query, model_name=None):
            raise exc

    for name in ("api.api_server", "src.api.api_server"):
        mod = sys.modules.get(name)
        if mod is not None:
            monkeypatch.setattr(mod, "RAGSystem", _BoomRag)

    with pytest.raises(HTTPException) as caught:
        await query_rag(
            QueryRequest(query="hello", session_id=SID),
            user_id="u1",
            _session_ctx=SID,
        )

    assert caught.value.status_code == 500
    assert caught.value.detail == "질의 처리 중 오류가 발생했습니다."
