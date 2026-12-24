"""그룹 단위 임베딩 재시도 회귀 테스트.

페이로드 상한으로 여러 그룹이 생겼을 때 한 그룹이 일시적 오류로 실패해도
성공한 그룹을 다시 임베딩하지 않고 실패한 그룹만 재시도해야 한다.
"""

from __future__ import annotations

import asyncio
import os
import threading
import unittest.mock as mock

import pytest

# 각 3000자 × 8개 = 24_000자 → 기본 상한 12_000자 기준 2개 그룹.
_TEXTS = [f"doc-{i}-".ljust(3000, "x") for i in range(8)]


def _make_real_embedder():
    """load_embedding_model 을 통해 실제 _NoTruncateOllamaEmbeddings 인스턴스 획득."""
    with (
        mock.patch.dict(
            os.environ,
            {"IS_UNIT_TEST": "false", "IS_CI_TEST": "false"},
            clear=False,
        ),
        mock.patch("core.session.SessionManager.set"),
    ):
        os.environ.pop("PYTEST_CURRENT_TEST", None)
        from core.model_loader import load_embedding_model

        inst = load_embedding_model("nomic-embed-text")
    return inst


class _GroupFailingClient:
    """한 그룹만 첫 호출에서 일시적 오류를 내는 결정론적 fake 클라이언트."""

    def __init__(self, fail_index: int, error_factory) -> None:
        self._fail_index = fail_index
        self._error_factory = error_factory
        self._lock = threading.Lock()
        self._failed_once = False
        self.calls: list[list[str]] = []

    def embed(
        self,
        model: str,
        input: list[str],
        truncate: bool = False,
        options: dict | None = None,
        keep_alive=None,
    ) -> dict[str, list[list[float]]]:
        texts = [input] if isinstance(input, str) else list(input)
        fail = False
        with self._lock:
            self.calls.append(texts)
            marker = f"doc-{self._fail_index}-"
            if not self._failed_once and any(t.startswith(marker) for t in texts):
                self._failed_once = True
                fail = True
        if fail:
            raise self._error_factory()
        return {"embeddings": [[float(int(t.split("-")[1]))] for t in texts]}

    def group_calls(self, doc_index: int) -> int:
        marker = f"doc-{doc_index}-"
        return sum(1 for call in self.calls if any(t.startswith(marker) for t in call))


def test_sync_retries_only_failed_payload_group() -> None:
    inst = _make_real_embedder()
    inner = inst._inner
    client = _GroupFailingClient(
        fail_index=4, error_factory=lambda: Exception("actively refused it.")
    )
    inner._client = client

    with mock.patch("time.sleep") as mock_sleep:
        result = inst.embed_documents(_TEXTS)

    assert result == [[float(i)] for i in range(8)]
    # 2개 그룹 + 실패한 그룹 1회 재시도 = 3회 (전체 배치 재시도였다면 4회)
    assert len(client.calls) == 3
    assert client.group_calls(0) == 1
    assert client.group_calls(4) == 2
    assert mock_sleep.call_count == 1


@pytest.mark.asyncio
async def test_async_retries_only_failed_payload_group() -> None:
    inst = _make_real_embedder()
    inner = inst._inner
    client = _GroupFailingClient(fail_index=4, error_factory=asyncio.TimeoutError)
    inner._client = client

    with mock.patch("asyncio.sleep", new=mock.AsyncMock()) as mock_sleep:
        result = await inner.aembed_documents(_TEXTS)

    assert result == [[float(i)] for i in range(8)]
    assert len(client.calls) == 3
    assert client.group_calls(0) == 1
    assert client.group_calls(4) == 2
    assert mock_sleep.await_count == 1
