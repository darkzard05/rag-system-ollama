import contextlib
import sys
import types
from pathlib import Path
from unittest.mock import patch

from core.session import SessionManager


def test_session_reset_for_new_file_batch_lock_and_state_parity():
    """
    reset_for_new_file()이 배치 처리를 통해 단 1회의 락 획득만 수행하며,
    기존 28개 개별 세팅과 완전히 동일한 상태를 구성하는지 검증
    """
    sid = "test_opt_session"
    SessionManager.init_session(sid)

    acquire_count = 0
    orig_acquire_lock = SessionManager._acquire_lock

    @contextlib.contextmanager
    def counting_acquire_lock(session_id):
        nonlocal acquire_count
        acquire_count += 1
        with orig_acquire_lock(session_id) as lock:
            yield lock

    with patch.object(
        SessionManager, "_acquire_lock", side_effect=counting_acquire_lock
    ):
        try:
            SessionManager.reset_for_new_file(session_id=sid)

            # As-Is(28개 개별 set + 기타 = ~31회) 대비 To-Be(reset_conversation, batch set, delete, add_status_log = 4회)로 대폭 축소됨을 검증
            assert acquire_count <= 4, (
                f"Lock was acquired {acquire_count} times; expected batch acquisition (<= 4)"
            )

            # 상태 무결성 검증 (핵심 플래그 및 기본값 유지 확인)
            assert SessionManager.get("pdf_processed", session_id=sid) is False
            assert SessionManager.get("rag_engine", session_id=sid) is None
            assert SessionManager.get("active_faiss_retriever", session_id=sid) is None
            assert SessionManager.get("active_bm25_retriever", session_id=sid) is None
            assert SessionManager.get("file_hash", session_id=sid) is None
            assert SessionManager.get("current_page", session_id=sid) == 1
            assert SessionManager.get("pdf_annotations", session_id=sid) == []
            assert SessionManager.get("manual_nav_ts", session_id=sid) == 0
            assert SessionManager.get("pdf_target_page", session_id=sid) is None
        finally:
            SessionManager.delete_session(sid)


def test_resource_manager_build_flashranker_deduplication():
    """
    get_flashranker와 use_flashranker가 중복 클로저 없이
    통합 빌더 함수를 사용하는지 확인
    """
    import core.resource_manager as rm_module
    from core.resource_manager import ResourceCoordinator

    assert hasattr(rm_module, "_build_flashranker"), (
        "_build_flashranker 통합 빌더가 존재해야 함"
    )
    assert not hasattr(ResourceCoordinator, "_evict_excess_build_locks"), (
        "데드코드 _evict_excess_build_locks는 제거되어야 함"
    )


def test_build_flashranker_passes_configured_max_length(monkeypatch):
    """RERANKER_MAX_LENGTH가 FlashRank Ranker 생성에 전달되어야 한다."""
    import core.resource_manager as rm_module

    calls: dict[str, object] = {}

    class _FakeRanker:
        def __init__(self, **kwargs):
            calls.update(kwargs)

    monkeypatch.setattr("flashrank.Ranker", _FakeRanker)
    monkeypatch.setattr(rm_module, "RERANKER_MAX_LENGTH", 384)

    ranker = rm_module._build_flashranker("test-model")

    assert isinstance(ranker, _FakeRanker)
    assert calls["model_name"] == "test-model"
    assert calls["max_length"] == 384


def test_build_flashranker_rebuilds_onnx_session_with_configured_threads(
    monkeypatch,
):
    """FlashRank ONNX 세션이 설정된 intra_op_num_threads로 재구성되어야 한다."""
    import flashrank.Config as flashrank_config

    import core.resource_manager as rm_module

    calls: dict[str, object] = {}

    class _FakeSessionOptions:
        def __init__(self) -> None:
            self.intra_op_num_threads = None

    class _FakeInferenceSession:
        def __init__(self, path, sess_options=None) -> None:
            calls["path"] = path
            calls["sess_options"] = sess_options

    class _FakeRanker:
        def __init__(self, **kwargs) -> None:
            self.session = "library default"
            self.model_dir = Path("cache") / kwargs["model_name"]

    fake_ort = types.ModuleType("onnxruntime")
    fake_ort.SessionOptions = _FakeSessionOptions
    fake_ort.InferenceSession = _FakeInferenceSession

    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    monkeypatch.setattr("flashrank.Ranker", _FakeRanker)
    monkeypatch.setattr(
        flashrank_config, "model_file_map", {"test-model": "model.onnx"}
    )
    monkeypatch.setattr(rm_module, "RERANKER_ONNX_INTRA_OP_THREADS", 8)

    ranker = rm_module._build_flashranker("test-model")

    assert isinstance(ranker.session, _FakeInferenceSession)
    assert calls["path"] == str(Path("cache/test-model/model.onnx"))
    assert calls["sess_options"].intra_op_num_threads == 8


def test_build_flashranker_leaves_listwise_ranker_untouched(monkeypatch):
    """session 속성이 없는 listwise 랭커는 ONNX 세션 교체 대상이 아니다."""
    import core.resource_manager as rm_module

    class _FakeRanker:
        def __init__(self, **kwargs) -> None:
            self.llm_model = "listwise"

    monkeypatch.setattr("flashrank.Ranker", _FakeRanker)

    ranker = rm_module._build_flashranker("rank_zephyr_7b_v1_full")

    assert isinstance(ranker, _FakeRanker)
    assert not hasattr(ranker, "session")


def test_build_flashranker_keeps_default_session_without_onnxruntime(monkeypatch):
    """onnxruntime를 못 불러오면 라이브러리 기본 세션을 유지한다."""
    import core.resource_manager as rm_module

    default_session = object()

    class _FakeRanker:
        def __init__(self, **kwargs) -> None:
            self.session = default_session
            self.model_dir = Path("cache") / kwargs["model_name"]

    monkeypatch.setattr("flashrank.Ranker", _FakeRanker)
    monkeypatch.setitem(sys.modules, "onnxruntime", None)

    ranker = rm_module._build_flashranker("test-model")

    assert ranker.session is default_session
