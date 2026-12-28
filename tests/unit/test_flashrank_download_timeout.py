"""FlashRank 모델 다운로드의 유한 타임아웃 검증.

회귀 배경: flashrank 0.2.10의 Ranker._download_model_files는
requests.get(url, stream=True)에 timeout이 없다. 정지된 다운로드가 시작
워밍업을 영구히 붙잡고 빌드 락을 점유하면 첫 쿼리 rerank와 LLM 워밍이
함께 막힌다. _build_flashranker는 이제 이 메서드를 서브클래스로 대체하고
_download_flashrank_model을 경유해 requests.get에 유한 타임아웃을 전달한다.

헤르메틱: 가짜 Ranker + 가짜 requests.get — 실 네트워크/모델 다운로드 없이
CI에서도 green이어야 한다.
"""

from __future__ import annotations

import io
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import requests

import core.resource_manager as rm_module
from core.resource_manager import _FLASHRANK_DOWNLOAD_TIMEOUT


class _FakeResponse:
    """requests.Response 최소 스텁: 컨텍스트 매니저 + 청크 이터레이터."""

    def __init__(self, payload: bytes, fail_after_chunks: int | None = None) -> None:
        self._payload = payload
        self._fail_after_chunks = fail_after_chunks

    def raise_for_status(self) -> None:
        return None

    def iter_content(self, chunk_size: int) -> Iterator[bytes]:
        for index, start in enumerate(range(0, len(self._payload), chunk_size)):
            if self._fail_after_chunks is not None and index >= self._fail_after_chunks:
                raise requests.exceptions.ReadTimeout("connection stalled mid-stream")
            yield self._payload[start : start + chunk_size]

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *exc_info: object) -> None:
        return None


def _install_fake_ranker(monkeypatch: pytest.MonkeyPatch) -> None:
    """flashrank 0.2.10 계약을 미러링한 가짜 flashrank.Ranker를 주입.

    Ranker._prepare_model_dir과 동일하게 모델 디렉터리가 없을 때만
    ``_download_model_files``를 호출한다. ``session`` 속성이 없으므로
    _build_flashranker는 listwise형 조기 반환 경로를 타고 onnxruntime에
    닿지 않는다.
    """

    class _FakeRanker:
        def __init__(self, model_name: str, cache_dir: Any, **kwargs: Any) -> None:
            self.cache_dir = Path(cache_dir)
            self.model_dir = self.cache_dir / model_name
            if not self.model_dir.exists():
                self._download_model_files(model_name)

    monkeypatch.setattr("flashrank.Ranker", _FakeRanker)


def test_flashrank_download_timeout_constant_is_finite_positive() -> None:
    """타임아웃 상수는 유한하고 양수여야 한다 (무한 대기가 회귀의 핵심)."""
    connect, read = _FLASHRANK_DOWNLOAD_TIMEOUT
    assert 0.0 < connect < float("inf")
    assert 0.0 < read < float("inf")


def test_build_flashranker_download_passes_bounded_timeout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """다운로드는 requests.get에 유한 타임아웃을 전달하고, 타임아웃 예외는
    _build_flashranker에서 전파되어야 한다."""
    _install_fake_ranker(monkeypatch)
    monkeypatch.setattr(rm_module, "MODEL_CACHE_DIR", tmp_path)

    seen: dict[str, Any] = {}

    def _stalling_get(url: str, **kwargs: Any) -> Any:
        seen["url"] = url
        seen.update(kwargs)
        raise requests.exceptions.ReadTimeout("simulated stalled download")

    monkeypatch.setattr(requests, "get", _stalling_get)

    with pytest.raises(requests.exceptions.ReadTimeout):
        rm_module._build_flashranker("test-model")

    assert seen["timeout"] == _FLASHRANK_DOWNLOAD_TIMEOUT
    assert seen["stream"] is True
    assert "test-model" in seen["url"]
    # 타임아웃이 응답 전에 발동했으므로 부분 아카이브가 남지 않는다.
    assert not (tmp_path / "test-model.zip").exists()


def test_build_flashranker_download_removes_partial_zip_on_midstream_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """스트림 중간 정지 시 부분 zip을 삭제하고 타임아웃을 전파한다."""
    _install_fake_ranker(monkeypatch)
    monkeypatch.setattr(rm_module, "MODEL_CACHE_DIR", tmp_path)

    def _flaky_get(url: str, **kwargs: Any) -> Any:
        # The helper reads 8192-byte chunks, so the payload must span more
        # than one chunk for the mid-stream failure to trigger.
        return _FakeResponse(b"PK\x03\x04" + b"x" * 20000, fail_after_chunks=1)

    monkeypatch.setattr(requests, "get", _flaky_get)

    with pytest.raises(requests.exceptions.ReadTimeout):
        rm_module._build_flashranker("test-model")

    assert not (tmp_path / "test-model.zip").exists()


def test_build_flashranker_download_extracts_zip_and_removes_archive(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """성공 경로는 flashrank와 동일하게 cache_dir에 추출 후 zip을 삭제한다."""
    _install_fake_ranker(monkeypatch)
    monkeypatch.setattr(rm_module, "MODEL_CACHE_DIR", tmp_path)

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zip_ref:
        zip_ref.writestr("test-model/inside.txt", "hello")
    payload = buf.getvalue()

    monkeypatch.setattr(requests, "get", lambda url, **kwargs: _FakeResponse(payload))

    rm_module._build_flashranker("test-model")

    assert (
        (tmp_path / "test-model" / "inside.txt").read_text(encoding="utf-8")
        == "hello"
    )
    assert not (tmp_path / "test-model.zip").exists()


def test_build_flashranker_download_cleans_corrupt_zip(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """200 응답이라도 zip 본문이 아니면 BadZipFile이 나고 아카이브가 남지 않는다."""
    _install_fake_ranker(monkeypatch)
    monkeypatch.setattr(rm_module, "MODEL_CACHE_DIR", tmp_path)

    monkeypatch.setattr(
        requests, "get", lambda url, **kwargs: _FakeResponse(b"<html>error</html>")
    )

    with pytest.raises(zipfile.BadZipFile):
        rm_module._build_flashranker("test-model")

    assert not (tmp_path / "test-model.zip").exists()


def test_build_flashranker_skips_download_when_model_dir_exists(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """모델 디렉터리가 이미 있으면 다운로드를 시도하지 않는다."""
    _install_fake_ranker(monkeypatch)
    monkeypatch.setattr(rm_module, "MODEL_CACHE_DIR", tmp_path)
    (tmp_path / "test-model").mkdir()

    def _no_get(url: str, **kwargs: Any) -> Any:
        raise AssertionError("requests.get must not run when the model dir exists")

    monkeypatch.setattr(requests, "get", _no_get)

    ranker = rm_module._build_flashranker("test-model")

    assert ranker.model_dir == tmp_path / "test-model"
