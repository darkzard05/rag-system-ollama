import subprocess
import sys
import time
from pathlib import Path

import core._loaders as loaders_mod
from core._loaders import _fetch_available_models_cached
from core.session import SessionManager


def test_new_session_initializes_with_dirty_keys():
    """RED: 신규 세션 생성 시 기본 상태가 UI로 미러링될 수 있도록 _dirty_keys가 채워져야 한다."""
    sid = "test_cold_start_session"
    SessionManager.reset()
    SessionManager.init_session(sid)

    assert SessionManager.has_pending_ui_sync(sid) is True, (
        "New session must mark initial state dirty so UI receives baseline SSoT values on first pass"
    )


def test_non_blocking_model_cache_instant_return(monkeypatch):
    """RED: 최초 모델 캐시 부재 상태에서 non_blocking_fallback=True 호출 시 지연 없이 즉시 반환해야 한다."""
    monkeypatch.setattr(loaders_mod, "_models_cache", None)

    t0 = time.perf_counter()
    models = _fetch_available_models_cached(non_blocking_fallback=True)
    elapsed = time.perf_counter() - t0

    assert elapsed < 0.01, f"Initial non-blocking fetch took too long: {elapsed:.4f}s"
    assert len(models) > 0


def test_loaders_import_does_not_pull_langchain_ollama() -> None:
    """Settings-dialog model resolution must stay import-light on cold start.

    Measured on the real app: clicking Settings right after cold start took
    ~2.5s to become operable because the dialog rerun imported
    ``core._loaders``, whose top-level ``langchain_ollama`` import costs
    ~2.9s in a fresh interpreter. The model-list resolver must be reachable
    without importing ``langchain_ollama``; the embedding subclass that
    actually needs it is built lazily on first access.
    """
    repo_root = Path(__file__).resolve().parents[2]
    probe = (
        "import sys\n"
        "sys.path.insert(0, 'src')\n"
        "import core._loaders as loaders\n"
        "models, _reachable = loaders.resolve_available_models_for_ui()\n"
        "assert models, 'resolver returned no models'\n"
        "assert 'langchain_ollama' not in sys.modules, (\n"
        "    'langchain_ollama imported by the dialog resolver path'\n"
        ")\n"
        "assert 'langchain_core.runnables.config' not in sys.modules, (\n"
        "    'langchain_core Embeddings base loaded by the resolver path'\n"
        ")\n"
        "capped = loaders._PayloadCappedEmbeddings\n"
        "from langchain_core.embeddings import Embeddings\n"
        "assert issubclass(capped, Embeddings), 'lazy capped subclass mismatch'\n"
        "cls = loaders._NoTruncateOllamaEmbeddings\n"
        "from langchain_ollama import OllamaEmbeddings\n"
        "assert issubclass(cls, OllamaEmbeddings), 'lazy subclass base mismatch'\n"
        "print('ok')\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=repo_root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, (
        f"probe failed:\nstdout={result.stdout}\nstderr={result.stderr}"
    )
    assert "ok" in result.stdout
