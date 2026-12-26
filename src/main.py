"""
RAG Chatbot 애플리케이션의 메인 진입점 파일입니다.
Streamlit 프레임워크를 기반으로 UI를 구성하고 세션 상태를 관리합니다.
"""

# P4 (조사: .omo/evidence/log-issue-fixes/p4_warning_source.md): langgraph 1.0.1의
# LangChainPendingDeprecationWarning("allowed_objects 기본값 변경 예정")은 모듈 임포트
# 시점(langgraph/checkpoint/serde/jsonplus.py 모듈 최상위 LC_REVIVER = Reviver())에
# 발생하며 앱의 JsonPlusSerializer 파라미터로는 제거할 수 없다. 경고 필터는
# list-index-0 우선(last-registered wins)이므로, langchain_core._api.deprecation이
# 임포트 시 자체 등록하는 필터보다 우리의 ignore가 나중에 등록(먼저 검사)되어야 한다.
# 따라서 (1) 해당 모듈을 먼저 임포트한 뒤 (2) 카테고리+메시지 범위로만 억제를
# 등록한다 — 다른 경고는 모두 그대로 유지된다.
import warnings

from langchain_core._api.deprecation import LangChainPendingDeprecationWarning

warnings.filterwarnings(
    "ignore",
    message="The default value of .allowed_objects. will change",
    category=LangChainPendingDeprecationWarning,
)

# [Path Bootstrap] 저장소 루트의 src/ 를 sys.path 에 추가하여
# `from common`/`from core` 식의 bare import 가 해석되도록 한다.
# (프로젝트 스크립트들이 사용하는 관례: scripts/test_app.py 등)
# 이 부트스트랩이 없으면 streamlit run src/main.py 가 저장소 루트에서
# 실행될 때 `No module named 'src.common'` 으로 실패한다.
import sys
from pathlib import Path

_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

# [Lazy Import용] 런타임에 필요한 모듈들
import asyncio
import atexit
import contextlib
import logging
import os
import tempfile
import threading
import time
from enum import Enum, auto
from pathlib import Path
from typing import Any, Literal, cast

# [OMP 가드] faiss-cpu는 libomp140(LLVM OpenMP)를, torch는 libiomp5md(Intel
# OpenMP)를 밴들한다. 두 런타임이 한 프로세스에서 초기화되면 둘 번째 초기화하는
# 쪽이 OMP Error #15로 네이티브 abort 한다. 측정: 신규 빌드(청킹 배치 산정/
# _warmup_faiss_import/_warm_heavy_imports가 torch를 임포트) 후 첫 faiss
# Index.search가 프로세스를 죽였다(exit 3, 재현 2/2). CI는 동일 충돌을 동일
# 환경변수로 이미 우회한다(.github/workflows/ci.yml, ci_parity.py;
# decisions.tsv 2026-11-26). 무거운/프로젝트 임포트보다 먼저 설정해야
# Streamlit UI와 FastAPI 진입점이 같은 프로세스에서 torch+faiss를 안전하게
# 공존시킬 수 있다. 게이트: tests/unit/test_omp_guard_gate.py
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import streamlit as st

from common.async_worker import AsyncWorker
from common.config import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_OLLAMA_MODEL,
    MSG_ERROR_OLLAMA_NOT_RUNNING,
)
from common.constants import FilePathConstants, StringConstants
from common.exceptions import EmptyPDFError
from common.logging_config import setup_logging
from common.utils import compute_file_hash, replace_file_with_retry, safe_cache_resource
from ui.strings import t

# 1. Streamlit 페이지 설정 (최우선 실행 - 가이드라인 준수)
st.set_page_config(
    page_title=StringConstants.PAGE_TITLE,
    layout=cast(Literal["centered", "wide"], StringConstants.LAYOUT),
    initial_sidebar_state="expanded",
)


# 2. 로깅 설정 (최상단, 서버당 1회만 초기화)
# LOG_LEVEL 환경변수로 DEBUG 전환 가능 (기본 INFO). JSON 파싱 실패 등 원시
# 출력 추적이 필요할 때 LOG_LEVEL=DEBUG 로 서버를 기동한다.
# RAG_LOG_FILE 로 파일 경로를 재지정할 수 있고, RAG_LOG_DISABLE_FILE=1 이면
# 파일 로깅을 끈다. 테스트(pytest)는 반드시 임시 경로를 사용해 운영
# logs/app.log 오염을 막는다.
def _resolve_log_file() -> Path | None:
    if os.getenv("RAG_LOG_DISABLE_FILE", "").lower() in {"1", "true", "yes", "on"}:
        return None
    override = os.getenv("RAG_LOG_FILE", "").strip()
    return Path(override) if override else FilePathConstants.LOG_FILE


@st.cache_resource
def _init_logging() -> logging.Logger:
    log_level = os.getenv("LOG_LEVEL", "INFO").upper()
    return setup_logging(log_level=log_level, log_file=_resolve_log_file())


logger = _init_logging()

MAX_FILE_SIZE_MB = StringConstants.MAX_FILE_SIZE_MB

# NumExpr 최대 스레드 설정 (CPU 코어 수 기반)
_numexpr_threads = os.cpu_count() or 4
os.environ.setdefault("NUMEXPR_MAX_THREADS", str(_numexpr_threads))

# 비동기 워커 초기화 (서버 인스턴스당 단일 이벤트 루프, nest_asyncio 대체)
_async_worker = AsyncWorker()

# 부팅 시각: VRAM 언로드 유예 판단에 사용한다 (프리웜과의 쓰래싱 방지).
_APP_START_TIME = time.monotonic()
_BOOT_VRAM_UNLOAD_GRACE_SECONDS = 120.0

# current_page / is_generating_answer are initialized via DEFAULT_SESSION_STATE
# and synced by UIBridge.sync_session(). pdf_target_page는 일회성 점프 토큰(dict
# 또는 None)으로 DEFAULT_SESSION_STATE에 포함되지 않으므로 여기서 초기화한다.
if "pdf_target_page" not in st.session_state:
    st.session_state.pdf_target_page = None


def _check_windows_integrity(uptime_seconds: float | None = None):
    """
    [Background] Windows 환경의 라이브러리 충돌을 체크하고 주기적으로 세션을 정리합니다.

    ``uptime_seconds`` 기동 후 경과 시간을 주입해 부팅 유예 기간을 검증할 수 있다.
    """
    current_uptime = (
        uptime_seconds
        if uptime_seconds is not None
        else (time.monotonic() - _APP_START_TIME)
    )
    try:
        from core.session import SessionManager

        # 1시간 이상 활동 없는 세션 정리 (물리적 파일 삭제 및 참조 해제 포함)
        SessionManager.cleanup_expired_sessions(max_idle_seconds=3600)
        # 세션이 하나도 없으면 Ollama 상주 모델을 명시 언로드한다.
        # 시간당 sweep에서만 발화하므로 활성 사용자에게는 영향이 없다.
        # (기본 keep_alive=5m가 1차 방어, 여기는 확정 정리.)
        # [부팅 유예] 기동 직후에는 백그라운드 프리웜이 모델을 VRAM에 올리는
        # 중이므로, 언로드를 보내면 로드/언로드 쓰래싱이 발생한다.
        try:
            if (
                current_uptime >= _BOOT_VRAM_UNLOAD_GRACE_SECONDS
                and SessionManager.get_stats().get("active_sessions", 0) == 0
            ):
                from common.async_worker import AsyncWorker
                from core.model_loader import ModelManager

                # 언로드 완료 시 프리워밍을 re-arm한다: 프로세스당 1회 제출
                # 가드만 있으면 재방문 사용자의 첫 질의가 콜드 스타트를 다시
                # 지불한다(clear_vram이 keep_alive=0으로 명시 언로드하므로).
                # 언로드 자체는 유지하고(유휴 VRAM 반납이 목적), 재워밍은
                # 다음 rerun(사용자 재접속)에서 재제출한다 — 즉각 재제출이
                # 아니라야 언로드/리로드 쓰래싱을 만들지 않는다.
                _warmup_state = _warmup_lifecycle()
                _unload_fut = AsyncWorker().submit(ModelManager.clear_vram())

                def _log_unload_done(fut):
                    try:
                        fut.result()
                    except Exception as ue:
                        logger.warning(
                            f"[SYSTEM] [CLEANUP] 유휴 VRAM 언로드 실패: {ue}"
                        )
                    else:
                        logger.info("[SYSTEM] [CLEANUP] 유휴 VRAM 언로드 완료")
                        _warmup_state["status"] = "needs-rearm"

                _unload_fut.add_done_callback(_log_unload_done)
        except Exception as ue:
            logger.warning(f"[SYSTEM] [CLEANUP] 유휴 VRAM 언로드 스킵: {ue}")
    except Exception as e:
        logger.error(f"[SYSTEM] [CLEANUP] 세션 정리 중 오류: {e}")

    import platform

    if platform.system() != "Windows" or os.getenv("GITHUB_ACTIONS") == "true":
        return

    try:
        import importlib.util

        if importlib.util.find_spec("torch") is None:
            logger.warning("[SYSTEM] [INTEGRITY] torch 모듈을 찾을 수 없습니다.")
            return

        with contextlib.suppress(ValueError, RuntimeError):
            logger.info("[SYSTEM] [INTEGRITY] Windows 라이브러리 무결성 점검 완료 (OK)")

    except Exception as e:
        logger.warning(f"[SYSTEM] [INTEGRITY] 점검 중 예외 발생: {e}")


UPLOAD_ORPHAN_TTL_S = 24 * 3600


def _cleanup_orphan_uploads() -> int:
    """참조되지 않고 TTL을 넘긴 ``upload_*.pdf`` 고아 파일을 회수한다.

    업로드 콜백의 legacy 재해시 스캔을 제거한 대가로, 크래시/강제 종료로
    남은 파일은 이 백그라운드 sweep 이 정리한다. 세션 개시 직후(프로세스
    부팅 60초 후) 한 번만 실행되므로, 그 시점에 살아 있는 세션의 경로는
    건드리지 않는다.
    """
    from core.session import SessionManager

    temp_dir = Path(FilePathConstants.TEMP_DIR)
    try:
        entries = list(temp_dir.glob("upload_*.pdf"))
    except OSError as e:
        logger.warning("[UPLOAD] 고아 파일 스캔 실패: %s", e)
        return 0

    referenced = {
        os.path.normcase(os.path.abspath(str(p)))
        for p in SessionManager.get_all_pdf_paths()
    }
    cutoff = time.time() - UPLOAD_ORPHAN_TTL_S
    removed = 0
    for entry in entries:
        try:
            if entry.stat().st_mtime > cutoff:
                continue
        except OSError as exc:
            # No silent swallowing: skip unreadable entries but leave a trace.
            logger.debug("[UPLOAD] skip unreadable entry %s: %s", entry, exc)
            continue
        if os.path.normcase(os.path.abspath(str(entry))) in referenced:
            continue
        if SessionManager.safe_remove_file(str(entry)):
            removed += 1
    if removed:
        logger.info("[UPLOAD] 고아 업로드 파일 %d개 정리 완료", removed)
    return removed


@st.cache_resource
def _start_global_background_worker():
    """
    [Singleton] 서버 인스턴스당 단 하나만 실행되는 백그라운드 워커입니다.
    세션 정리 및 시스템 무결성 점검을 주기적으로 수행합니다.
    """

    def maintenance_loop():
        logger.info("[SYSTEM] 전역 백그라운드 워커 시작됨")
        # [부팅 유예] 첫 sweep 전에 프리웜이 끝날 시간을 준다. Worker 시작
        # 시각을 고정해 Streamlit rerun으로 모듈 전역이 재할당돼도 유예가
        # 리셋되지 않게 한다.
        started_at = time.monotonic()
        time.sleep(60)
        # [UPLOAD-GC] 업로드 콜백에서 legacy 재해시 스캔을 제거했으므로,
        # 참조되지 않는 오래된 `upload_*.pdf` 는 여기서 한 번만 회수한다.
        with contextlib.suppress(Exception):
            _cleanup_orphan_uploads()
        while True:
            with contextlib.suppress(Exception):
                _check_windows_integrity(uptime_seconds=time.monotonic() - started_at)
            # 1시간(3600초) 대기 후 반복
            time.sleep(3600)

    thread = threading.Thread(
        target=maintenance_loop, name="GlobalMaintenanceWorker", daemon=True
    )
    thread.start()
    return thread


def _get_available_models_cached(non_blocking_fallback: bool = False):
    """Ollama 모델 목록을 프로세스 전역 TTL 캐시로 조회합니다.

    캐시의 단일 진원은 ``core._loaders._fetch_available_models_cached`` 의
    프로세스 전역 TTL 캐시(성공 300s / 실패 15s)다. Streamlit 세션과 무관하게
    모든 세션이 공유하므로 새 탭/새로고침마다 ``list()`` HTTP 호출(최대 5s)이
    다시 발생하지 않는다. 실패는 짧게만 캐시해 Ollama가 늦게 기동해도 UI가
    오류 상태로 오래 고정되지 않는다.

    ``non_blocking_fallback=True`` 는 UI 메인 스레드용으로, 캐시 미스 시
    동기 HTTP 호출 없이 백그라운드 갱신만 예약하고 기본 모델을 즉시 반환한다.

    Caveat: Ollama CLI에서 신규 모델을 pull한 경우 사이드바의 "모델 새로고침"
    버튼(``on_refresh_models`` → ``clear_available_models_cache``)으로
    명시적으로 갱신해야 한다.
    """
    from core.model_loader import get_available_models

    return get_available_models(non_blocking_fallback=non_blocking_fallback)


def _load_available_models(non_blocking_fallback: bool = True) -> list[str]:
    """Ollama 모델 목록을 동적으로 조회하여 반환합니다.

    기본값은 UI 메인 스레드를 블로킹하지 않는 fast path다. 명시적 새로고침처럼
    최신 값이 즉시 필요한 경로만 ``non_blocking_fallback=False`` 로 호출한다.
    get_available_models는 Ollama 미연결 시 기본 모델과 오류 문자열을 함께
    반환할 수 있으므로, UI에 노출되면 안 되는 오류 문자열은 걸러냅니다.
    조회가 실패(타임아웃/비정상 종료 등)하면 안전하게 기본 모델로 폴백합니다.
    """
    try:
        models = _get_available_models_cached(
            non_blocking_fallback=non_blocking_fallback
        )
    except Exception:
        logger.exception("[SYSTEM] Ollama 모델 목록 조회 실패, 기본 모델로 대체")
        return [DEFAULT_OLLAMA_MODEL]

    filtered = [m for m in models if m != MSG_ERROR_OLLAMA_NOT_RUNNING]
    return filtered or [DEFAULT_OLLAMA_MODEL]


def _is_ollama_reachable() -> bool:
    """Return True if the cached model list indicates Ollama is reachable.

    Reads the cached result through the non-blocking path (no extra blocking
    call) and checks for the sentinel error string or an empty list.
    """
    try:
        models = _get_available_models_cached(non_blocking_fallback=True)
    except Exception:
        return False
    return bool(models) and MSG_ERROR_OLLAMA_NOT_RUNNING not in models


def _warm_available_models() -> None:
    """RC-C: 프로세스 부트 시 Ollama 모델 목록을 비동기 프리워밍합니다.

    ``_get_available_models_cached`` 는 프로세스 전역 TTL 캐시(성공 300s)이므로
    부팅 시 데몬 스레드에서 최대 1회 조회해 캐시를 데우고, 첫 사용자 렌더가
    ~5s 블로킹(list 호출)되는 것을 막는다. Ollama 미연결 시 예외는 무시 —
    첫 렌더의 기존 폴백/스피너가 보완.
    """
    try:
        _get_available_models_cached(non_blocking_fallback=True)
    except Exception:
        logger.debug("[SYSTEM] model-list warmup skipped (Ollama not ready)")


_UI_IMPORT_WARMUP_DELAY_S = 0.2
_ML_IMPORT_WARMUP_DELAY_S = 3.0
_TOKENIZER_WARMUP_DELAY_S = 3.0


def _warm_heavy_imports() -> None:
    """메인 렌더 프레임과 경합하지 않도록 무거운 모듈을 두 단계로 선행 임포트.

    업로드 콜백과 1페이지 뷰어가 즉시 캐시된 모듈을 쓰도록 pymupdf 를 가장
    먼저 예열하고, faiss / torch 는 유휴 시간까지 미룬다. 지연 ML 임포트 도중
    업로드·빌드가 시작되면 각 항목 직전에 양보해 Import Lock/GIL 경합을 막는다.

    ``numpy``/``pandas``/``cloudpickle`` are warmed here because Streamlit
    widget hashing imports them lazily on the first custom-component
    (``pdf_viewer``) call, which would otherwise land in the upload frame.

    ``streamlit_pdf_viewer`` 는 백그라운드 스레드에서 임포트하면
    ``declare_component`` 가 ScriptRunContext 부재로 등록을 건너뛰어 뷰어가
    404 가 되므로 여기서 예열하지 않는다. 대신 첫 empty-state 렌더에서
    ``viewer.render_pdf_area`` 가 스크립트 스레드 등록을 수행하고, 실제
    뷰어 렌더도 같은 accessor 로 registry 상태를 재확인한다.
    """
    from core.session import SessionManager

    time.sleep(_UI_IMPORT_WARMUP_DELAY_S)
    for mod_name in ("pymupdf", "numpy", "pandas", "cloudpickle"):
        try:
            __import__(mod_name)
        except Exception as exc:
            logger.debug(f"[WARMUP] {mod_name} import skipped: {exc}")

    remaining = _ML_IMPORT_WARMUP_DELAY_S - _UI_IMPORT_WARMUP_DELAY_S
    if remaining > 0:
        time.sleep(remaining)
    for mod_name in ("faiss", "torch"):
        if SessionManager.any_session_flag("new_file_uploaded", "is_building_rag"):
            logger.debug(
                "[WARMUP] active upload/build detected — %s import yielded",
                mod_name,
            )
            return
        try:
            __import__(mod_name)
        except Exception as exc:
            logger.debug(f"[WARMUP] {mod_name} import skipped: {exc}")


# 프로세스 시작 직후(import 직후) 백그라운드 웜업 — UI 첫 렌더 블로킹 제거.
# st.cache_resource 가드로 rerun마다 스레드가 재생성되는 것을 막는다.
@st.cache_resource(show_spinner=False)
def _start_model_list_warmup() -> bool:
    threading.Thread(
        target=_warm_available_models, name="model-list-warmup", daemon=True
    ).start()
    threading.Thread(
        target=_warm_heavy_imports, name="heavy-import-warmup", daemon=True
    ).start()
    return True


@safe_cache_resource(show_spinner=False)
def _init_temp_directory():
    """임시 디렉토리를 초기화합니다."""
    temp_path = Path(FilePathConstants.TEMP_DIR).absolute()
    temp_path.mkdir(parents=True, exist_ok=True)
    logger.info(f"[SYSTEM] [INIT] 임시 디렉토리 준비 완료: {temp_path}")
    return str(temp_path)


def _cleanup_current_file():
    """모든 세션에서 사용 중인 임시 파일을 삭제합니다. (종료 핸들러용)

    "default" 세션만 정리하면 다른 세션의 임시 PDF가 남으므로,
    전체 세션의 경로를 수집하여 삭제합니다.
    """
    from core.session import SessionManager

    try:
        paths = SessionManager.get_all_pdf_paths()
        for path in paths:
            SessionManager.safe_remove_file(path)
    except Exception:
        logger.warning("PDF temp cleanup failed", exc_info=True)


def _cleanup_coord_cache() -> None:
    """프로세스 종료 시 좌표 캐시를 정리합니다 (지연 임포트로 부팅 지연 방지)."""
    with contextlib.suppress(Exception):
        from cache.coord_cache import coord_cache

        asyncio.run(coord_cache.close())


@st.cache_resource
def _register_cleanup_handlers():
    """[Singleton] 프로세스 종료 핸들러를 단 한 번만 등록합니다."""
    atexit.register(_cleanup_current_file)
    atexit.register(_cleanup_coord_cache)
    logger.info("[SYSTEM] 프로세스 종료 핸들러 등록 완료")
    return True


# 앱 시작 시 초기화 수행 (캐싱으로 인해 최초 1회만 작동)
_init_temp_directory()
_start_global_background_worker()
_register_cleanup_handlers()

# F1: attach the Streamlit UI-sync adapter so SessionManager can mirror state
# into st.session_state without core importing streamlit.
from core.session import SessionManager
from ui.session_sync import StreamlitSessionSync

SessionManager.set_ui_sync(StreamlitSessionSync())


async def _warmup_models() -> str:
    """사용자 상호작용 발생 시 즉각 양보하는 안전한 백그라운드 프리워밍 (1회 시도).

    ``core._loaders.WarmupOutcome`` 값 중 하나를 반환한다: "completed",
    "yielded"(상호작용 감지/코어 양보), "ollama_down", "contended",
    "failed"(코어 예외), "skipped"(테스트 환경). 재시도는
    ``_warmup_with_retry``가 이 결과로 결정한다.
    """
    from common.config import is_test_env

    if is_test_env():
        return "skipped"

    # 2.5초 대기를 100ms 단위 폴링으로 분할해 사용자 상호작용을 즉시 감지한다.
    # 프리로드/모델 로드가 첫 질의를 막지 않도록 업로드·빌드·생성 시작 시 중단.
    for _ in range(25):
        await asyncio.sleep(0.1)
        if SessionManager.any_session_flag(
            "new_file_uploaded",
            "is_building_rag",
            "is_generating_answer",
        ):
            logger.info("[WARMUP] 사용자 상호작용 감지 — 프리워밍 즉시 중단")
            return "yielded"

    from core.model_loader import _warmup_models as _core_warmup

    try:
        return await _core_warmup()
    except Exception as e:
        logger.debug(f"[WARMUP] warmup interrupted or failed: {e}")
        return "failed"


# [WARMUP] 프로세스(서버) 단위 프리웜 라이프사이클.
# Streamlit은 스크립트 rerun 시 모듈 최상위 코드를 새 모듈 네임스페이스에서
# 재실행하고, 새 탭/새로고침은 별도 세션(st.session_state)을 만든다. 따라서
# 모듈 전역 변수나 세션 플래그는 프로세스 단위 보장이 안 된다. 프로세스
# 전역인 st.cache_resource 싱글턴을 상태 보관소로 사용한다.
#
# "제출 1회 = 완료" 일회성 가드는 양보/중단/슬롯 경합 시 프리웜을 프로세스
# 생애 영구 소진시켜 첫 질의가 콜드 스타트를 지불하게 하고, 유휴 VRAM
# 언로드(clear_vram) 후에는 재워밍 경로가 전혀 없었다. 일회성 가드 대신
# 상태 기계로 변경: pending/needs-rearm/aborted → (재)제출,
# running/completed → 스킵.
_WARMUP_RETRY_BACKOFF_S = (2.0, 4.0, 8.0, 16.0, 30.0, 30.0, 30.0, 30.0, 30.0)


@st.cache_resource(show_spinner=False)
def _warmup_lifecycle() -> dict[str, Any]:
    """프로세스 전역 프리워밍 상태: {"status": str, "lock": threading.Lock}.

    status 전이: pending → running → completed | aborted; 유휴 VRAM 언로드
    완료 시 스윕이 needs-rearm을 설정한다. lock은 스크립트 스레드들 사이의
    check-then-set 경쟁(두 세션 동시 rerun)을 막는다.
    """
    return {"status": "pending", "lock": threading.Lock()}


async def _warmup_with_retry() -> None:
    """프리워밍이 완료되거나 예산 소진까지 유한 백오프로 재시도합니다.

    1회 양보(사용자 상호작용/Ollama 미연결/추론 슬롯 경합)는 영구 포기가
    아니다: 백오프 후 다시 확인해 유휴가 되면 웜한다. 예산 소진 시
    "aborted" 상태를 남기고 종료하며, 이후 re-arm(유휴 VRAM 언로드 등)이
    재제출할 수 있다.
    """
    state = _warmup_lifecycle()
    outcome = "failed"
    for attempt in range(len(_WARMUP_RETRY_BACKOFF_S) + 1):
        outcome = await _warmup_models()
        if outcome in ("completed", "skipped"):
            state["status"] = "completed"
            return
        if attempt < len(_WARMUP_RETRY_BACKOFF_S):
            await asyncio.sleep(_WARMUP_RETRY_BACKOFF_S[attempt])
    state["status"] = "aborted"
    logger.info(
        "[WARMUP] 프리워밍 재시도 예산 소진 (마지막 결과: %s) — 이후 첫 쿼리에서 로드됨",
        outcome,
    )


def _trigger_global_warmup() -> bool:
    """상태당 프리웜을 최대 1회 제출합니다 (re-arm 시 재제출)."""
    state = _warmup_lifecycle()
    with state["lock"]:
        if state["status"] in ("running", "completed"):
            return True
        state["status"] = "running"
    coro = _warmup_with_retry()
    try:
        _async_worker.submit(coro)
    except Exception as e:
        coro.close()  # 미제출 코루틴의 "never awaited" 경고 방지
        state["status"] = "pending"
        logger.warning(f"[WARMUP] 모델 프리웜 실패 — 첫 쿼리에서 로드됨: {e}")
    return True


def _active_build_state(session_id: str | None = None):
    """Return the non-terminal BuildState when a build is genuinely active.

    ``is_building_rag`` alone can outlive a failed dispatch or a stale test
    fixture. Requiring a non-terminal state prevents a permanently stuck flag
    from blocking future uploads.
    """
    from core.build_state import is_terminal
    from core.session import SessionManager

    if not SessionManager.get("is_building_rag", False, session_id):
        return None
    build = SessionManager.get_build_state(session_id=session_id)
    if build is None or is_terminal(build.phase):
        return None
    return build


def _persist_upload_atomically(target: str, content: bytes) -> None:
    """Write ``content`` to ``target`` via unique temp file + os.replace.

    In-place ``open(..., "wb")`` truncates the destination, so a concurrent
    reader can observe a torn PDF. Windows also rejects replaces while a
    reader holds the file, hence the bounded retry loop.
    """
    target_path = Path(target)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target_path.name}.", suffix=".tmp", dir=str(target_path.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        replace_file_with_retry(tmp_path, target_path)
    finally:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            logger.debug("Temp file cleanup failed", exc_info=True)


def on_file_upload() -> None:
    from core.session import SessionManager

    uploaded_file = st.session_state.get("pdf_uploader")
    if uploaded_file is None or not hasattr(uploaded_file, "type"):
        return

    # A build is already running. The sidebar uploader is disabled in that
    # state, but programmatic/race uploads still reach this callback; reject
    # them before reset_for_new_file can clobber the in-flight build state.
    if _active_build_state() is not None and not SessionManager.get(
        "new_file_uploaded", False
    ):
        _post_upload_error(
            "A document is already being analyzed. Please wait for it to finish."
        )
        return

    if uploaded_file.type != "application/pdf":
        _post_upload_error("Invalid PDF file. Please upload a file in PDF format.")
        return

    file_size_mb = uploaded_file.size / (1024 * 1024)
    if file_size_mb > MAX_FILE_SIZE_MB:
        _post_upload_error(
            f"File is too large ({file_size_mb:.2f} MB). Please upload a file no larger than {MAX_FILE_SIZE_MB} MB."
        )
        return

    # [멱등 가드] Streamlit rerun/더블 트리거로 on_change 콜백이 동일 파일에
    # 대해 중복 발동되는 것을 차단한다. 해시 계산 전에 세션에 처리 중 플래그를
    # 선점 세트하여, 재진입 시점에 이미 처리 중이면 즉시 종료한다.
    upload_guard_key = "file_upload_in_progress"
    if SessionManager.get(upload_guard_key, False):
        return
    SessionManager.set(upload_guard_key, True)
    try:
        _process_uploaded_file(uploaded_file)
    finally:
        SessionManager.set(upload_guard_key, False)


def _find_cached_upload(
    temp_dir: str, file_bytes: bytes, uploaded_hash: str
) -> str | None:
    """해시 기반 결정론적 파일명(Content-Addressed)으로 O(1) 파일 존재 여부 확인.

    Legacy ``upload_*.pdf`` 재스캔은 폐지했다. 동일 크기 후보를 SHA-256으로
    다시 해시하는 비용이 업로드 콜백에서 파일 크기에 비례해 커졌기 때문이다
    (실측: 5.5MB에서 67ms, 43MB에서 258ms). 고아 파일 회수는
    ``_cleanup_orphan_uploads`` 가 백그라운드에서 담당한다.
    """
    if not uploaded_hash:
        return None
    target_file = Path(temp_dir) / f"upload_{uploaded_hash}.pdf"
    try:
        if target_file.is_file() and target_file.stat().st_size == len(file_bytes):
            return str(target_file)
    except OSError:
        logger.debug("Reuse check failed; rewriting upload", exc_info=True)
    return None


_PENDING_UPLOAD_KEY = "pending_upload_persist"


class FlushOutcome(Enum):
    """Result of a deferred upload flush attempt."""

    NO_PENDING = auto()
    PERSISTED = auto()
    STALE = auto()
    MISSING_BYTES = auto()
    IO_ERROR = auto()
    INVALID_PENDING = auto()


def _pending_upload_hash(pending: dict[str, Any]) -> str | None:
    value = pending.get("file_hash")
    return str(value) if value else None


def get_pending_upload_bytes(session_id: str) -> bytes | None:
    """Return deferred upload bytes from the session SSoT (read-only).

    The bytes live inside ``pending_upload_persist`` so they survive reruns and
    are visible to both the viewer and the background worker without relying on
    module globals or ``st.session_state``.
    """
    from core.session import SessionManager

    pending = SessionManager.get(_PENDING_UPLOAD_KEY, None, session_id)
    if not isinstance(pending, dict):
        return None
    data = pending.get("file_bytes")
    return data if isinstance(data, bytes) and data else None


def _discard_pending_upload(session_id: str, expected_file_hash: str | None) -> None:
    """Delete the pending record only while it still belongs to this upload."""
    from core.session import SessionManager

    current = SessionManager.get(_PENDING_UPLOAD_KEY, None, session_id)
    if not isinstance(current, dict):
        return
    if (
        expected_file_hash is not None
        and _pending_upload_hash(current) != expected_file_hash
    ):
        return
    SessionManager.delete(_PENDING_UPLOAD_KEY, session_id)


def _rollback_pending_upload(
    session_id: str, *, expected_file_hash: str | None = None
) -> None:
    """지연 저장 실패 시 세션을 '문서 없음' 상태로 되돌린다.

    콜백 시점에는 아직 문서가 게시되지 않았으므로, 실패 후에도 PREPARING
    패널이 반쯤 쓰인 파일을 가리키는 상태가 남지 않아야 한다. ``file_hash`` 가
    이미 다른 업로드로 바뀌었다면 최신 업로드 상태를 건드리지 않는다.
    """
    from core.session import SessionManager

    if expected_file_hash is not None:
        current_hash = str(SessionManager.get("file_hash", None, session_id) or "")
        if current_hash != expected_file_hash:
            logger.info(
                "[UPLOAD] rollback skipped; newer upload owns session "
                "(session=%s expected=%s current=%s)",
                session_id,
                expected_file_hash,
                current_hash or None,
            )
            return

    _discard_pending_upload(session_id, expected_file_hash)
    SessionManager.set("pdf_file_path", None, session_id=session_id)
    SessionManager.delete("first_page_preview", session_id)
    SessionManager.delete("total_pages", session_id)
    SessionManager.delete("total_pages_file_hash", session_id)
    SessionManager.delete("file_hash", session_id)
    SessionManager.delete("last_uploaded_file_name", session_id)
    # [COLLECTION] 지연 쓰기가 실패한 업로드의 풀 항목은 존재하지 않는 파일을
    # 가리키므로 제거한다 (문서 전환이 없는 파일을 고르지 못하게). 해시 가드가
    # 위쪽에 있어 newer upload의 항목은 여기서 살아남는다. 해시가 없는 pending
    # 은 등록도 되지 않았으므로(등록 측 빈 해시 스킵) 제거할 항목도 없다.
    if expected_file_hash:
        SessionManager.remove_doc_from_pool(expected_file_hash, session_id)
    SessionManager.set("new_file_uploaded", False, session_id=session_id)
    SessionManager.set("is_building_rag", False, session_id=session_id)
    SessionManager.reset_build_state(session_id)
    message = "Error while saving the uploaded file. Please try again."
    SessionManager.set("pdf_processing_error", message, session_id=session_id)
    _post_upload_error(message, session_id)
    # 쓰기 실패는 백그라운드 스레드에서 발견될 수 있으므로, UI가 롤백 상태를
    # 즉시 반영하도록 best-effort 리런을 요청한다.
    try:
        from common.async_worker import request_session_rerun

        request_session_rerun(session_id)
    except Exception:
        logger.debug("[UPLOAD] rollback rerun request skipped", exc_info=True)


def _cleanup_previous_upload(old_path: str, target: str) -> None:
    """새 파일 기록 후 이전 업로드 파일을 정리한다 (백그라운드 호출 전용)."""
    from core.session import SessionManager
    from services.monitoring.notification_system import SystemNotifier

    if not old_path or old_path == target:
        return
    # reset_for_new_file already removed this session's reference, so any
    # remaining reference belongs to another session.
    still_referenced = SessionManager.get_all_pdf_paths().count(old_path) > 0
    if not still_referenced and not SessionManager.safe_remove_file(old_path):
        logger.warning(f"이전 업로드 파일 삭제 실패 (잠금 가능): {old_path}")
        SystemNotifier.warning(f"이전 파일 정리에 실패했습니다: {old_path}")


def _flush_pending_upload(
    session_id: str,
    *,
    expected_file_hash: str | None = None,
    defer_old_cleanup: bool = False,
) -> FlushOutcome:
    """첫 프레임 렌더 이후, 빌드 디스패치 이전에 지연된 업로드 쓰기를 수행한다.

    ``expected_file_hash`` 가 주어지면 현재 pending 레코드가 해당 업로드의
    것일 때만 처리한다. 다른 업로드가 pending 을 교체했다면 ``STALE`` 을
    반환하고 상태를 전혀 건드리지 않는다.

    ``defer_old_cleanup=True`` 는 동기 메인 스레드(예: needs_rag_rebuild 분기)
    에서 호출될 때 이전 파일 삭제의 Windows 잠금 백오프가 UI를 막지 않도록
    별도 데몬 스레드로 넘긴다. 새 업로드 경로는 ``_bg_rebuild_task`` 내부의
    ``asyncio.to_thread`` 에서 실행되므로 인라인 정리가 안전하다.
    """
    from core.session import SessionManager

    pending = SessionManager.get(_PENDING_UPLOAD_KEY, None, session_id)
    if not isinstance(pending, dict):
        return FlushOutcome.NO_PENDING

    pending_hash = _pending_upload_hash(pending)
    if expected_file_hash is not None and pending_hash != expected_file_hash:
        logger.info(
            "[UPLOAD] stale pending upload ignored (session=%s expected=%s current=%s)",
            session_id,
            expected_file_hash,
            pending_hash,
        )
        return FlushOutcome.STALE

    target = str(pending.get("target_path") or "")
    if not target:
        _discard_pending_upload(session_id, pending_hash)
        _rollback_pending_upload(session_id, expected_file_hash=pending_hash)
        return FlushOutcome.INVALID_PENDING

    if pending.get("needs_write"):
        file_bytes = pending.get("file_bytes")
        if not isinstance(file_bytes, bytes) or not file_bytes:
            logger.error("[UPLOAD] 지연 저장 실패: 업로드 바이트 유실")
            _discard_pending_upload(session_id, pending_hash)
            _rollback_pending_upload(session_id, expected_file_hash=pending_hash)
            return FlushOutcome.MISSING_BYTES
        try:
            _persist_upload_atomically(target, file_bytes)
        except OSError as e:
            logger.error("[UPLOAD] 파일 저장 실패: %s", e, exc_info=True)
            _discard_pending_upload(session_id, pending_hash)
            _rollback_pending_upload(session_id, expected_file_hash=pending_hash)
            return FlushOutcome.IO_ERROR

    # 디스크 기록 성공 후에만 pending 을 해제한다. 그 사이 새 업로드가
    # pending 을 교체했다면 그 레코드는 보존한다.
    _discard_pending_upload(session_id, pending_hash)

    old_path = pending.get("old_path")
    if old_path and old_path != target:
        if defer_old_cleanup:
            threading.Thread(
                target=_cleanup_previous_upload,
                args=(str(old_path), target),
                name="upload-old-cleanup",
                daemon=True,
            ).start()
        else:
            _cleanup_previous_upload(str(old_path), target)
    return FlushOutcome.PERSISTED


def _validate_pending_upload(
    session_id: str, expected_file_hash: str | None
) -> FlushOutcome:
    """Validate pending upload identity/bytes without performing disk I/O."""
    from core.session import SessionManager

    pending = SessionManager.get(_PENDING_UPLOAD_KEY, None, session_id)
    if not isinstance(pending, dict):
        return FlushOutcome.NO_PENDING
    pending_hash = _pending_upload_hash(pending)
    if expected_file_hash is not None and pending_hash != expected_file_hash:
        return FlushOutcome.STALE
    if not str(pending.get("target_path") or ""):
        return FlushOutcome.INVALID_PENDING
    if pending.get("needs_write"):
        data = pending.get("file_bytes")
        if not isinstance(data, bytes) or not data:
            return FlushOutcome.MISSING_BYTES
    return FlushOutcome.PERSISTED


def _process_uploaded_file(uploaded_file) -> None:
    """실제 업로드 처리 로직. on_file_upload 가 멱등 가드 후 호출한다."""
    from core.session import SessionManager
    from services.monitoring.notification_system import SystemNotifier
    from ui.components.common import navigate_to_page

    sid = SessionManager.get_session_id()
    SessionManager.set("pdf_upload_start_time", time.perf_counter(), session_id=sid)
    last_file_name = SessionManager.get("last_uploaded_file_name", session_id=sid)
    last_file_hash = SessionManager.get("file_hash", session_id=sid)
    # reset_for_new_file clears pdf_file_path; capture the old path first so
    # cleanup can still run after the new file is committed.
    old_path = SessionManager.get("pdf_file_path", session_id=sid)

    file_bytes = b""
    try:
        # uploaded_file는 BytesIO와 유사한 객체이므로 포인터를 리셋하여 전체 바이트를 계산합니다.
        uploaded_file.seek(0)
        file_bytes = uploaded_file.read()
        uploaded_file.seek(0)
        uploaded_hash = compute_file_hash("", data=file_bytes)
    except Exception:
        uploaded_hash = ""

    # [확장자 위조 방지 및 1페이지 선행 추출]
    # 업로드 검증 시점에 이미 열려 있는 문서 객체로부터 1페이지 바이트를 즉시
    # 추출해 두면, 뷰어 첫 프레임이 디스크 재오픈/재파싱 없이 렌더링된다.
    first_page_bytes = b""
    try:
        import pymupdf as fitz  # lazy import: 검증이 필요한 시점에만 로드

        if not file_bytes:
            raise ValueError("PDF file is empty.")
        with fitz.open(stream=file_bytes, filetype="pdf") as upload_doc:
            page_count = len(upload_doc)
            if page_count < 1:
                raise ValueError("PDF file has no pages.")
            first_doc = fitz.open()
            try:
                first_doc.insert_pdf(upload_doc, from_page=0, to_page=0)
                # garbage=0으로 객체 테이블 전수 스캔은 피하되, deflate=True로
                # 비압축 스트림/폰트가 큰 PDF의 WebSocket 전송 payload를 줄인다.
                first_page_bytes = first_doc.tobytes(garbage=0, deflate=True)
            finally:
                first_doc.close()
    except Exception as e:
        logger.warning(f"손상되었거나 읽을 수 없는 PDF 업로드 차단: {e}")
        _post_upload_error(
            "The PDF file is corrupted or unreadable. Please upload a valid PDF file."
        )
        return

    # Same-file re-upload after a failed/cancelled build is a retry, not a
    # no-op: the previous terminal state never produced an engine, so the
    # "already uploaded" shortcut would strand the user on the error panel.
    from core.build_state import BuildPhase

    build_state = SessionManager.get_build_state(session_id=sid)
    retry_after_failure = build_state is not None and build_state.phase in (
        BuildPhase.ERROR,
        BuildPhase.CANCELLED,
    )
    if (
        uploaded_file.name != last_file_name
        or uploaded_hash != last_file_hash
        or retry_after_failure
    ):
        temp_dir = os.path.abspath(FilePathConstants.TEMP_DIR)
        cached_path = _find_cached_upload(temp_dir, file_bytes, uploaded_hash)
        # [UX] 새 파일 전환: 대화/플래그를 렌더 전(콜백 시점)에 초기화하여
        # 업로드 직후 불필요한 전체 rerun 없이도 빈 화면 깜빡임이 사라진다.
        # (reset_for_new_file이 current_page/pdf_annotations/pdf_target_page 초기화 포함)
        SessionManager.reset_for_new_file(session_id=sid)
        from ui.components.reference_plan import discard_prewarm_session

        discard_prewarm_session(sid)

        if cached_path is not None:
            tmp_path = cached_path
            needs_write = False
            logger.info(f"[UPLOAD] 동일 파일 재사용 (dedup): {tmp_path}")
        else:
            tmp_path = os.path.join(temp_dir, f"upload_{uploaded_hash}.pdf")
            needs_write = True

        # [FAST-PATH 동기화] file_hash와 last_uploaded_file_name을 미리보기 등록과
        # 동시에 배치 기록한다. 뷰어가 first_page_preview의 해시 일치 검사를 즉시
        # 통과하도록 보장하며, 세션 락 획득/해제를 1회로 묶는다.
        fast_path_updates: dict[str, Any] = {
            "total_pages": page_count,
            "total_pages_file_hash": uploaded_hash,
            "file_hash": uploaded_hash,
            "last_uploaded_file_name": uploaded_file.name,
        }
        if first_page_bytes:
            fast_path_updates["first_page_preview"] = {
                "file_hash": uploaded_hash,
                "bytes": first_page_bytes,
            }
        SessionManager.set(session_id=sid, **fast_path_updates)

        # === [추가 시작] Frame 1에서 우측 분석 패널이 1페이지 뷰어와 동시 출력되도록 즉시 초기화 ===
        # init_build_state 는 is_building_rag 까지 단일 락에서 함께 게시한다.
        SessionManager.init_build_state(
            file_name=uploaded_file.name,
            file_hash=uploaded_hash,
            session_id=sid,
        )
        # === [추가 끝] ===

        # 새 문서는 항상 1페이지부터: 단일 navigate_to_page(1) 경로로
        # SessionManager.current_page를 리셋한다. 위젯 키(INTERACTIVE_KEYS)는
        # 직접 쓰지 않으며, 네비 입력 위젯은 렌더 시 매니저에서 default를 받는다.
        # reset_for_new_file이 pdf_target_page 토큰(저장소)을 이미 삭제했으므로
        # UI 미러만 정리한다.
        navigate_to_page(1)
        st.session_state.pop("pdf_target_page", None)

        # [DEFER-PERSIST] 디스크 쓰기는 첫 프레임(뷰어 위젯 생성) 이후
        # `_flush_pending_upload` 로 미룬다. 1페이지 뷰어는 아래에서 등록한
        # `first_page_preview` 바이트만으로 렌더되므로, 파일이 아직 없어도
        # 첫 프레임은 유효하다. bytes 는 pending 레코드에 함께 넣어 rerun
        # 경계를 넘어도 viewer 와 worker 가 같은 SSoT 를 읽게 한다.
        publish_updates: dict[str, Any] = {
            _PENDING_UPLOAD_KEY: {
                "target_path": tmp_path,
                "needs_write": needs_write,
                "old_path": old_path,
                "file_name": uploaded_file.name,
                "file_hash": uploaded_hash,
                "file_bytes": file_bytes if needs_write else None,
            },
            "pdf_file_path": tmp_path,
            "new_file_uploaded": True,
        }
        SessionManager.set(session_id=sid, **publish_updates)
        # [COLLECTION] 문서를 세션 doc_pool에 등록한다: 이후 업로드가 세션을
        # 대체해도 파일은 보존되고, 문서 목록에서 언제든 다시 활성화할 수
        # 있다. ready는 빌드 성공 시 _bg_rebuild_task 꼬리가 True로 표시한다.
        # 실패한 지연 쓰기는 _rollback_pending_upload이 항목을 제거한다.
        if uploaded_hash:
            SessionManager.add_doc_to_pool(
                uploaded_hash,
                uploaded_file.name,
                tmp_path,
                total_pages=page_count,
                ready=False,
                session_id=sid,
            )
        SystemNotifier.success(f"Document uploaded: {uploaded_file.name}")
    else:
        SystemNotifier.success(f"'{uploaded_file.name}' was already uploaded.")


def on_new_chat() -> None:
    """새 대화 시작: 문서/파이프라인은 유지하고 대화만 초기화합니다."""
    from core.session import SessionManager

    current_sid = SessionManager.get_session_id()
    SessionManager.reset_conversation(current_sid)
    # Plans/prewarm futures belong to the cleared conversation too; discard
    # them here so late completions cannot hydrate the fresh timeline.
    from ui.components.reference_plan import discard_prewarm_session

    discard_prewarm_session(current_sid)
    # Per-message streaming HTML caches belong to the cleared conversation.
    for key in [k for k in st.session_state if str(k).startswith("_stream_html_")]:
        del st.session_state[key]
    # 버튼 위젯 interaction 자체가 리런을 유발하므로 명시 rerun 금지 (중복 리런 방지).


def on_model_change(selected: str | None = None) -> None:
    from core.session import SessionManager
    from ui.components.sidebar import resolve_model_option

    # The widget key may hold a format_func label during a callback (Streamlit
    # serializes selectbox state as the formatted string). Normalize both sides
    # so a locale change never stores a display label as the model id. The
    # optional value lets the settings Save button commit a staged draft.
    selected = resolve_model_option(
        selected if selected is not None else st.session_state.get("model_selector")
    )
    last = resolve_model_option(SessionManager.get("last_selected_model"))

    if not selected or "---" in selected or selected == last:
        return

    SessionManager.set("last_selected_model", selected)
    if SessionManager.get("pdf_processed"):
        SessionManager.set("needs_qa_chain_update", True)


def on_embedding_change(selected: str | None = None) -> None:
    from core.session import SessionManager

    if selected is None:
        selected = st.session_state.get("embedding_model_selector")
    last = SessionManager.get("last_selected_embedding_model")

    if not selected or selected == last:
        return

    SessionManager.set("last_selected_embedding_model", selected)
    SessionManager.set("embedder", None)
    SessionManager.delete("embedder_model_name")
    if SessionManager.get("pdf_file_path"):
        SessionManager.set("needs_rag_rebuild", True)


def on_refresh_models() -> None:
    """Ollama 모델 목록을 재조회하여 사이드바 셀렉터를 갱신합니다."""
    from core.model_loader import clear_available_models_cache

    # 코어 프로세스 전역 TTL 캐시를 무효화해야 신규 pull 모델이 보인다.
    clear_available_models_cache()
    # 명시적 새로고침은 최신 값이 즉시 필요하므로 동기 조회를 허용한다.
    st.session_state.available_models_list = _load_available_models(
        non_blocking_fallback=False
    )
    # 버튼 위젯 interaction 자체가 리런을 유발하므로 명시 rerun 금지 (중복 리런 방지).


def _render_app_layout(
    available_models: list[str] | None = None, ollama_reachable: bool | None = None
) -> None:
    from core.session import SessionManager
    from ui.components.sidebar import render_pending_dialogs, render_settings_content

    is_swapping_model = bool(SessionManager.get("is_swapping_model", False))
    current_file_name = SessionManager.get("last_uploaded_file_name")

    def _render_sidebar_and_dialogs() -> None:
        # Runs right after render_chat_input_area (see render_main_content) so
        # a chat submission handled there has already armed is_generating_answer
        # when the sidebar renders: the streaming run must emit the app-scoped
        # Settings button, because Streamlit queues fragment reruns behind an
        # active run and the locked modal could not open mid-answer.
        is_generating = bool(SessionManager.get("is_generating_answer", False))
        if is_generating:
            # The sidebar chrome rendered in its locked state during this run.
            # Mark it so the clean stream tail does not skip st.rerun() (which
            # would leave the locked caption/disabled uploader stale after the
            # answer ends). render_chat_input_area ran earlier in this run and
            # only saw the pre-submit flag, hence the mark is needed here too.
            SessionManager.set("_ui_rendered_while_generating", True)
        with st.sidebar:
            render_settings_content(
                file_uploader_callback=on_file_upload,
                model_selector_callback=on_model_change,
                embedding_selector_callback=on_embedding_change,
                new_chat_callback=on_new_chat,
                refresh_models_callback=on_refresh_models,
                is_generating=is_generating,
                is_swapping_model=is_swapping_model,
                current_file_name=current_file_name,
                available_models=available_models,
                ollama_reachable=ollama_reachable,
            )

        # The settings modal must be created outside st.sidebar so it stays
        # centered over the main app. Only one dialog may be open per script run.
        render_pending_dialogs(
            model_selector_callback=on_model_change,
            embedding_selector_callback=on_embedding_change,
            new_chat_callback=on_new_chat,
            refresh_models_callback=on_refresh_models,
            is_generating=is_generating,
            is_swapping_model=is_swapping_model,
            current_file_name=current_file_name,
            available_models=available_models,
            ollama_reachable=ollama_reachable,
        )

    from ui.ui import render_main_content

    render_main_content(after_input=_render_sidebar_and_dialogs)


def _handle_pending_tasks() -> None:
    from core.session import SessionManager

    current_sid = SessionManager.get_session_id()
    # [DEFER-PERSIST] 신규 업로드의 디스크 쓰기는 메인 스크립트 스레드가 아니라
    # _bg_rebuild_task 의 asyncio.to_thread 에서 수행된다 (Run #1 종료 지연 제거).
    # needs_rag_rebuild 는 업로드 콜백을 거치지 않을 수 있으므로 아래 분기에서
    # 별도로 flush 를 보장한다.
    is_building = bool(SessionManager.get("is_building_rag", False, current_sid))
    is_generating = bool(SessionManager.get("is_generating_answer", False, current_sid))
    needs_rerun = False

    if not is_building and not is_generating:
        _BUILD_RERUN_LAST.pop(current_sid, None)
        has_pending = (
            SessionManager.get("new_file_uploaded", False, current_sid)
            or SessionManager.get("needs_rag_rebuild", False, current_sid)
            or SessionManager.get("needs_qa_chain_update", False, current_sid)
        )
        if not has_pending:
            return

    def _safe_dispatch(kind: str, coro: Any, build_token: str | None = None) -> None:
        """백그라운드 디스패치를 감싸 실패 시 플래그가 영구 잔류되지 않게 한다.

        ``run_in_background_worker`` 가 submit 에서 실패하면 ``_on_complete``
        가 영원히 호출되지 않아 ``is_building_rag``/``needs_*`` 플래그가
        굳어 입력창이 비활성화된다(INT-입력동결). 디스패치 직후 죽으면
        여기서 플래그를 롤백한다.

        rebuild 실패 처리는 디스패치 시점에 캡처한 빌드 토큰을 소유한 경우에만
        수행한다. 그 사이 새 빌드가 세션을 소유하게 됐으면(토큰 불일치) 실패는
        이 워커의 것이므로 새 빌드의 BuildState·세션 스칼라를 건드리지 않는다.
        """
        from common.utils import run_in_background_worker

        try:
            run_in_background_worker(coro, current_sid)
        except Exception as exc:
            logger.error("[MAIN] 백그라운드 디스패치 실패 (%s): %s", kind, exc)
            if kind == "rebuild":
                from core.build_state import fail_build, is_terminal

                current_build = SessionManager.get_build_state(session_id=current_sid)
                if build_token is not None:
                    if (
                        current_build is None
                        or current_build.build_token != build_token
                    ):
                        logger.warning(
                            "[MAIN] stale rebuild dispatch failure ignored "
                            "(session=%s)",
                            current_sid,
                        )
                        return
                elif current_build is not None and not is_terminal(current_build.phase):
                    # 토큰 미캡처 경로: 살아 있는 빌드는 소유가 증명되지 않으므로
                    # 빌드 상태도 스칼라도 건드리지 않는다.
                    logger.warning(
                        "[MAIN] unowned rebuild dispatch failure ignored (session=%s)",
                        current_sid,
                    )
                    return
                SessionManager.set("needs_rag_rebuild", True, current_sid)
                if current_build is not None and not is_terminal(current_build.phase):
                    message = t("build_error_dispatch")
                    SessionManager.finalize_build_state(
                        fail_build(current_build, message),
                        session_id=current_sid,
                    )
            elif kind == "qa_update":
                SessionManager.set("needs_qa_chain_update", True, current_sid)
                # 정상 경로의 finally(1724행)가 실행되지 않았으므로 가드도 해제한다.
                # 남기면 다음 rerun이 분기를 건너뛰어 입력창이 영구 잠긴다.
                SessionManager.set("is_swapping_model", False, current_sid)
            SessionManager.set("is_building_rag", False, current_sid)
            SessionManager.set(
                "pdf_processing_error",
                t("build_error_dispatch"),
                current_sid,
            )
            _BUILD_RERUN_LAST.pop(current_sid, None)

    if SessionManager.get(
        "new_file_uploaded", False, current_sid
    ) and not SessionManager.get("is_generating_answer", False, current_sid):
        current_file_path = SessionManager.get("pdf_file_path", None, current_sid)
        current_file_name = SessionManager.get(
            "last_uploaded_file_name", None, current_sid
        )
        current_file_hash = str(SessionManager.get("file_hash", "", current_sid) or "")
        current_embedding_model = (
            SessionManager.get("last_selected_embedding_model", None, current_sid)
            or DEFAULT_EMBEDDING_MODEL
        )

        # [UPLOAD-PREFLIGHT] Discard an upload whose bytes vanished before a
        # worker is dispatched. Disk writes stay in the worker.
        preflight = _validate_pending_upload(current_sid, current_file_hash or None)
        if preflight is FlushOutcome.STALE:
            logger.info(
                "[UPLOAD] stale pending upload blocked build dispatch "
                "(session=%s expected=%s)",
                current_sid,
                current_file_hash or None,
            )
            return
        if preflight in (
            FlushOutcome.MISSING_BYTES,
            FlushOutcome.INVALID_PENDING,
        ):
            if preflight is FlushOutcome.MISSING_BYTES:
                logger.error("[UPLOAD] 지연 저장 실패: 업로드 바이트 유실")
            _rollback_pending_upload(
                current_sid, expected_file_hash=current_file_hash or None
            )
            return

        SessionManager.set("new_file_uploaded", False, current_sid)

        # 이미 업로드 핸들러에서 생성되었는지 확인 후 없을 때만 폴백 생성
        if SessionManager.get_build_state(session_id=current_sid) is None:
            SessionManager.init_build_state(
                str(current_file_name or "document.pdf"),
                current_file_hash,
                session_id=current_sid,
            )
        SessionManager.set("is_building_rag", True, current_sid)
        # [UX-FIRST-PAGE] 백그라운드 태스크의 초기 preparing -> extracting 위상 전이가
        # 첫 페이지 페인트 보호 윈도우(0.8s) 동안 즉각 리런을 유발하지 않도록 기준 시각을 등록한다.
        _record_build_rerun_last(current_sid, time.monotonic(), "preparing")

        _dispatch_build = SessionManager.get_build_state(session_id=current_sid)
        _owned_build_token = (
            _dispatch_build.build_token if _dispatch_build is not None else None
        )
        _safe_dispatch(
            "rebuild",
            _bg_rebuild_task(
                current_sid,
                current_file_path,
                current_file_name,
                current_embedding_model,
                expected_file_hash=current_file_hash,
                expected_build_token=_owned_build_token,
                defer_seconds=_BUILD_START_DELAY_S,
            ),
            build_token=_owned_build_token,
        )
        # [UX-FIRST-PAGE] 신규 파일 업로드 직후 st.rerun()을 호출하지 않는다.
        # 첫 렌더링 프레임에서 브라우저가 좌측 PDF 1페이지 뷰어를 즉시 화면에
        # 온전히 페인트하도록 보장한다. 분석 패널은 백그라운드 워커의 첫 위상
        # 이벤트가 자연스러운 Rerun을 트리거할 때 렌더링된다.
        needs_rerun = False

    elif (
        SessionManager.get("needs_rag_rebuild", False, current_sid)
        and not is_building
        and not SessionManager.get("is_generating_answer", False, current_sid)
    ):
        current_file_path = SessionManager.get("pdf_file_path", None, current_sid)
        current_file_name = SessionManager.get(
            "last_uploaded_file_name", None, current_sid
        )
        current_file_hash = str(SessionManager.get("file_hash", "", current_sid) or "")
        current_embedding_model = SessionManager.get(
            "last_selected_embedding_model", None, current_sid
        )
        expected_hash = current_file_hash or None

        # 이전 파일 정리의 잠금 백오프가 UI 스레드를 막지 않도록 위임한다.
        flush_outcome = _flush_pending_upload(
            current_sid,
            expected_file_hash=expected_hash,
            defer_old_cleanup=True,
        )
        if flush_outcome not in (
            FlushOutcome.PERSISTED,
            FlushOutcome.NO_PENDING,
        ):
            SessionManager.set("needs_rag_rebuild", False, current_sid)
            SessionManager.set("is_building_rag", False, current_sid)
            if flush_outcome is FlushOutcome.STALE:
                logger.info(
                    "[UPLOAD] stale pending upload blocked rag rebuild "
                    "(session=%s expected=%s)",
                    current_sid,
                    expected_hash,
                )
            return

        SessionManager.set("needs_rag_rebuild", False, current_sid)
        SessionManager.set("is_building_rag", True, current_sid)
        SessionManager.set("active_faiss_retriever", None, current_sid)
        SessionManager.set("active_bm25_retriever", None, current_sid)
        SessionManager.delete("active_retriever_hash", current_sid)
        SessionManager.delete("active_retriever_embedder_key", current_sid)

        # [FIX] 임베딩 변경 재빌드도 동기 init으로 즉시 running 카드를 노출한다.
        if current_file_name:
            SessionManager.init_build_state(
                str(current_file_name),
                current_file_hash,
                session_id=current_sid,
            )

        _dispatch_build = SessionManager.get_build_state(session_id=current_sid)
        _owned_build_token = (
            _dispatch_build.build_token if _dispatch_build is not None else None
        )
        _safe_dispatch(
            "rebuild",
            _bg_rebuild_task(
                current_sid,
                current_file_path,
                current_file_name,
                current_embedding_model,
                expected_file_hash=current_file_hash,
                expected_build_token=_owned_build_token,
            ),
            build_token=_owned_build_token,
        )
        needs_rerun = True

    elif SessionManager.get("needs_qa_chain_update", False, current_sid):
        SessionManager.set("needs_qa_chain_update", False, current_sid)
        # [INT-3] 이미 교체 진행 중이면 중복 디스패치 금지 (is_swapping_model 가드)
        if not SessionManager.get("is_swapping_model", False, current_sid):
            SessionManager.set("is_swapping_model", True, current_sid)

            _safe_dispatch(
                "qa_update",
                _bg_update_qa_chain(
                    current_sid,
                    expected_generation=SessionManager.get_session_generation(
                        current_sid
                    ),
                ),
            )
        needs_rerun = True

    if needs_rerun:
        st.rerun()


def _ensure_ui_globals() -> None:
    """Pass-1-safe UI bootstrap: session init + bridge sync."""
    from core.session import SessionManager
    from ui.bridge import UIBridge

    SessionManager.init_session()
    UIBridge.sync_session()


@safe_cache_resource(show_spinner=False)
def _start_tokenizer_warmup() -> bool:
    """서버당 1회, 첫 렌더 이후 백그라운드에서 임베딩 토크나이저를 예열한다."""

    def _run() -> None:
        from core.session import SessionManager

        time.sleep(_TOKENIZER_WARMUP_DELAY_S)
        if SessionManager.any_session_flag("new_file_uploaded", "is_building_rag"):
            logger.debug("[MAIN] startup tokenizer warmup yielded to active build")
            return
        try:
            from core.chunking import warm_embedding_tokenizer

            warm_embedding_tokenizer()
        except Exception as e:
            logger.debug("[MAIN] startup tokenizer warmup failed: %s", e)

    threading.Thread(target=_run, name="tokenizer-warmup", daemon=True).start()
    return True


def main() -> None:
    from core.session import SessionManager
    from ui.ui import inject_custom_css

    _t_main = time.perf_counter()
    inject_custom_css()  # light import (ui.ui only); CSS lands in the first frame
    _ensure_ui_globals()  # baseline state 원자적 동기화
    logger.debug("[PERF] main(): css+globals took %.3fs", time.perf_counter() - _t_main)

    # 모델 목록 해석은 첫 페인트 경로에서 하지 않는다. 목록이 실제로 필요한
    # 것은 설정 다이얼로그뿐이므로 해석은 다이얼로그가 열리는 래런에서 수행한다
    # (sidebar._render_settings_modal; non-blocking 캐시 조회라 동기 HTTP 없음).
    # core._loaders는 langchain_ollama를 모듈 로드 시점에 임포트하지 않으므로
    # (임베딩 서브클래스는 지연 빌드) 이 해석은 콜드 스타트 직후 클릭에도
    # 무거운 임포트를 스크립트 스레드에 부과하지 않는다.

    if SessionManager.get("pdf_file_path") and not SessionManager.get("pdf_processed"):
        SessionManager.clear_generation_flags(SessionManager.get_session_id())

    # 도달 불가 안내는 사이드바(`sidebar_ollama_hint`)가 단일 지점에서 담당한다.
    # 메인 블록에 st.error 를 삽입하면 두 컬럼 위에 끼어들어 뷰어를 밀어낸다.

    _t_layout = time.perf_counter()
    _render_app_layout(available_models=None, ollama_reachable=None)
    logger.debug(
        "[PERF] main(): _render_app_layout took %.3fs",
        time.perf_counter() - _t_layout,
    )

    _t_pending = time.perf_counter()
    _handle_pending_tasks()
    logger.debug(
        "[PERF] main(): _handle_pending_tasks took %.3fs",
        time.perf_counter() - _t_pending,
    )

    if SessionManager.get("is_first_run"):
        SessionManager.set("is_first_run", False)

    # [FIX-DEFER-WARMUP] 첫 프레임 UI(온보딩 가이드 패널 포함)가 완벽히 그려진 후 유휴 시간에 프리웜 실행
    _trigger_global_warmup()
    logger.debug(
        "[PERF] main(): TOTAL first paint complete in %.3fs",
        time.perf_counter() - _t_main,
    )

    # [FIX-GIL-CONTENTION] 모델 목록/pymupdf 예열 스레드는 첫 프레임이
    # 완전히 그려진 뒤에 시작한다. 모듈 임포트 시점에 띄우면 메인 렌더
    # 스레드와 GIL을 경합해 첫 페인트가 지연된다.
    _start_model_list_warmup()
    _start_tokenizer_warmup()


# 빌드 진행 Rerun 제어: 메이저 위상(Phase) 전이 시에만 전역 Rerun을 허용한다.
# 동일 위상 내의 세부 진행률(%) 변경은 전역 main() 리런을 유발하지 않는다.
_INITIAL_PAINT_WINDOW_S = 2.5
_MIN_BUILD_RERUN_INTERVAL_S = 2.0
_BUILD_RERUN_LAST_CAP = 512
_BUILD_RERUN_LAST: dict[str, tuple[float, str]] = {}


def _record_build_rerun_last(
    session_id: str, timestamp: float, phase_name: str
) -> None:
    """Record the last build-progress rerun marker with FIFO eviction."""
    _BUILD_RERUN_LAST.pop(session_id, None)
    _BUILD_RERUN_LAST[session_id] = (timestamp, phase_name)
    while len(_BUILD_RERUN_LAST) > _BUILD_RERUN_LAST_CAP:
        _BUILD_RERUN_LAST.pop(next(iter(_BUILD_RERUN_LAST)))


def _build_failure_message(exc: BaseException) -> str:
    """User-facing build failure message; specific when the cause is known."""
    if isinstance(exc, EmptyPDFError):
        return t("build_error_no_text")
    return t("build_error_generic")


# [PAINT-GRACE] 신규 업로드 직후 빌드 워커의 CPU 작업(임베더 로드/파싱)이
# 서버 스레드의 첫 렌더 및 델타 전송과 겹치지 않도록 유예한다.
# E2E 실측: 파일 선택 → 첫 캔버스 페인트가 ~1.45s(그중 서버 콜백~0.12s,
# 컴포넌트 부팅 ~0.92s)이므로, 브라우저가 1페이지 캔버스를 그리는 동안
# 빌드 파싱/임베더 로드가 CPU/GIL을 점유하지 않도록 1.2s 를 준다.
_BUILD_START_DELAY_S = 1.2


def _request_build_progress_rerun(session_id: str, phase_name: str) -> None:
    """전역 Rerun을 최소 간격 쓰로틀로 제한해 트리거합니다.

    위상 전이와 동일 위상 내 세부 진행률 갱신을 모두 같은 최소 간격
    (_MIN_BUILD_RERUN_INTERVAL_S)으로 제한합니다. 동일 위상을 영원히
    차단하면 긴 추출 구간에서 화면이 첫 스냅샷에 고정되므로, 최소 간격
    쓰로틀이 폭주 방지를 단독으로 맡습니다. 업로드 직후 첫 페인트 보호
    윈도우(_INITIAL_PAINT_WINDOW_S) 동안에는 모든 비-terminal 이벤트를
    억제합니다.
    """
    from core.build_state import BuildPhase, is_terminal
    from core.session import SessionManager

    if not SessionManager.get("is_building_rag", False, session_id):
        _BUILD_RERUN_LAST.pop(session_id, None)
        return
    build = SessionManager.get_build_state(session_id=session_id)
    if build is not None and (
        is_terminal(build.phase) or build.phase == BuildPhase.DONE
    ):
        _BUILD_RERUN_LAST.pop(session_id, None)
        return

    now = time.monotonic()
    last = _BUILD_RERUN_LAST.get(session_id)

    # [UX-FIRST-PAGE] 업로드 직후 첫 페인트 보호 윈도우(0.8s) 내에서는 어떤
    # 비-terminal 위상 전이도 rerun을 유발하지 않는다. 마커는 갱신하지 않아
    # 윈도우 시작 시각이 고정되며, 윈도우가 끝난 뒤 첫 이벤트가 패널을 갱신한다.
    if (
        last is not None
        and last[1] == "preparing"
        and (now - last[0] < _INITIAL_PAINT_WINDOW_S)
    ):
        return

    # [RERUN-THROTTLE] 위상이 바뀌더라도 최소 간격 이내면 풀 리런을 건너뛴다.
    # pdf_viewer 재전송까지 포함하는 전역 리런 폭주를 막아 첫 페이지 렌더를
    # 보호한다. 터미널 상태는 _on_complete/완료 로직이 즉시 반영한다.
    if last is not None and (now - last[0] < _MIN_BUILD_RERUN_INTERVAL_S):
        return

    _record_build_rerun_last(session_id, now, phase_name)
    try:
        from common.async_worker import request_session_rerun

        request_session_rerun(session_id)
    except ImportError:
        return


async def _bg_rebuild_task(
    session_id: str,
    file_path: str,
    file_name: str,
    embedder_name: str,
    *,
    expected_file_hash: str | None = None,
    expected_build_token: str | None = None,
    defer_seconds: float = 0.0,
):
    """
    [Background Task] 업로드된 파일과 선택된 모델을 사용하여 RAG 파이프라인을 비동기로 재구축합니다.

    ``defer_seconds`` 는 첫 페이지 페인트와 CPU/GIL을 경합하지 않도록 워커
    본체 시작을 늦추는 유예 시간이다. 유예 후에는 반드시 상태를 다시
    확인하므로(아래 stale 체크) 그 사이 새 업로드가 와도 안전하다.
    """
    import asyncio

    if defer_seconds > 0:
        await asyncio.sleep(defer_seconds)

    from core.build_state import (
        BuildEvent,
        BuildPhase,
        cancel_build,
        complete_build,
        fail_build,
        is_terminal,
    )
    from core.model_loader import ModelManager
    from core.rag_core import RAGSystem
    from core.session import SessionManager

    SessionManager.set_session_id(session_id)
    worker_file_hash = str(
        expected_file_hash
        if expected_file_hash is not None
        else SessionManager.get("file_hash", "", session_id) or ""
    )

    # A newer upload may have reset/replaced the build state before this
    # worker body runs. Never touch flags/state in that case.
    _initial_state = SessionManager.get_build_state(session_id=session_id)
    if expected_file_hash is not None and (
        _initial_state is None or _initial_state.file_hash != expected_file_hash
    ):
        logger.info(
            "[MAIN] stale build worker ignored (session=%s expected=%s current=%s)",
            session_id,
            expected_file_hash,
            None if _initial_state is None else _initial_state.file_hash,
        )
        return
    if expected_build_token is not None and (
        _initial_state is None or _initial_state.build_token != expected_build_token
    ):
        # Same-file replacement has a different per-build token: this worker's
        # build is gone even though the file hash still matches.
        logger.info(
            "[MAIN] stale build worker ignored by token (session=%s)", session_id
        )
        return
    _entry_build_token = (
        _initial_state.build_token if _initial_state is not None else None
    )

    def _fail_setup_before_main_try(exc: Exception) -> None:
        """Terminalize a failure in the setup segment before the main try.

        The main except/finally only guards build_pipeline. An exception in
        the flush/init segment used to escape the worker and strand the
        session in PREPARING with is_building_rag stuck True, locking the
        uploader until a manual refresh. Only the worker that still owns
        this file hash may terminalize the state.
        """
        logger.error(f"Background RAG rebuild setup error: {exc}", exc_info=True)
        error_msg = _build_failure_message(exc)
        current = SessionManager.get_build_state(session_id=session_id)
        # Scope the terminalization to this worker's own build identity: the
        # dispatch token when threaded, otherwise the token adopted at entry.
        # A same-file replacement (different token) must survive this failure.
        _owned_setup_token = (
            expected_build_token
            if expected_build_token is not None
            else _entry_build_token
        )
        if (
            current is not None
            and current.file_hash == worker_file_hash
            and (
                _owned_setup_token is None or current.build_token == _owned_setup_token
            )
        ):
            if not is_terminal(current.phase):
                SessionManager.finalize_build_state(
                    fail_build(current, error_msg), session_id=session_id
                )
                try:
                    SessionManager.add_message(
                        "assistant",
                        error_msg,
                        msg_type="build_error",
                        msg_id=f"build_{session_id}",
                        session_id=session_id,
                    )
                except Exception as msg_exc:
                    logger.warning(f"[MAIN] setup failure message skipped: {msg_exc}")
            SessionManager.set("is_building_rag", False, session_id=session_id)
            SessionManager.set("rebuild_error", error_msg, session_id=session_id)
            SessionManager.set("pdf_processing_error", error_msg, session_id=session_id)
            SessionManager.set("pdf_processed", False, session_id=session_id)
            _BUILD_RERUN_LAST.pop(session_id, None)

    # [DEFER-PERSIST] 지연된 업로드 쓰기를 메인 스크립트 스레드 밖에서 완료한
    # 뒤에만 build_pipeline 으로 진입한다. bytes/hash 는 pending SSoT 에 있으므로
    # worker 에 ScriptRunContext 가 없어도 된다.
    try:
        flush_outcome = await asyncio.to_thread(
            _flush_pending_upload,
            session_id,
            expected_file_hash=expected_file_hash or None,
        )
        if flush_outcome in (
            FlushOutcome.STALE,
            FlushOutcome.MISSING_BYTES,
            FlushOutcome.IO_ERROR,
            FlushOutcome.INVALID_PENDING,
        ):
            if flush_outcome is FlushOutcome.STALE:
                logger.info(
                    "[UPLOAD] stale pending flush ignored (session=%s expected=%s)",
                    session_id,
                    expected_file_hash,
                )
            # rollback already cleared the build state for missing bytes/IO errors.
            return

        _after_flush_state = SessionManager.get_build_state(session_id=session_id)
        if expected_file_hash is not None and (
            _after_flush_state is None
            or _after_flush_state.file_hash != expected_file_hash
        ):
            logger.info(
                "[MAIN] stale build worker ignored after flush "
                "(session=%s expected=%s current=%s)",
                session_id,
                expected_file_hash,
                None if _after_flush_state is None else _after_flush_state.file_hash,
            )
            return
        if expected_build_token is not None and (
            _after_flush_state is None
            or _after_flush_state.build_token != expected_build_token
        ):
            logger.info(
                "[MAIN] stale build worker ignored after flush by token (session=%s)",
                session_id,
            )
            return

        SessionManager.set("rebuild_error", None, session_id=session_id)
        SessionManager.set("rebuild_start_time", time.time(), session_id=session_id)
        # 단일 상태 객체 초기화 (3B: 평탄 레거시 이중기록 폐지).
        # 업로드 콜백에서 이미 동기 init한 동일 파일의 비터미널 상태가 있으면
        # 재사용한다 (started_at 보존, 첫 페인트의 running 카드와 연속성 유지).
        _existing = SessionManager.get_build_state(session_id=session_id)
        if expected_build_token is not None and (
            _existing is None or _existing.build_token != expected_build_token
        ):
            # Replaced (or cleared) during setup: never adopt or overwrite the
            # replacement build from a stale worker.
            logger.info(
                "[MAIN] stale build worker ignored at init by token (session=%s)",
                session_id,
            )
            return
        if (
            _existing is None
            or _existing.file_name != file_name
            or _existing.file_hash != worker_file_hash
            or is_terminal(_existing.phase)
        ):
            SessionManager.init_build_state(
                file_name,
                worker_file_hash,
                session_id=session_id,
            )
        else:
            # Reuse a live non-terminal state for continuity. Do NOT clear
            # rebuild_cancelled here: a cancel that arrived during the defer/
            # flush window is a legitimate request for THIS build and must
            # survive to the checkpoints below. A genuinely new build clears
            # the flag via init_build_state.
            SessionManager.set("is_building_rag", True, session_id=session_id)

        _started_state = SessionManager.get_build_state(session_id=session_id)
        # Per-build identity is the uuid build_token, never started_at: rapid
        # same-file re-inits collide on the same clock tick while tokens differ.
        # Core identity guard for progress events: only this worker's build
        # token may advance the stored state (see update_build_state).
        worker_build_token = (
            _started_state.build_token if _started_state is not None else None
        )

        def _is_current_build() -> bool:
            """True only while this worker's BuildState is still the session's own."""
            current = SessionManager.get_build_state(session_id=session_id)
            if current is None or not worker_build_token:
                return False
            return (
                current.build_token == worker_build_token
                and current.file_hash == worker_file_hash
            )

        # 타임라인에 분석 시작 메시지 추가 (하나의 메시지를 업데이트)
        # on_file_upload가 만든 자리표시자(msg_id=build_{session_id})를 재사용하여
        # 빈 대화 깜빡임 없이 진행 상황이 그 위에 업데이트된다.
        build_msg_id = f"build_{session_id}"
        SessionManager.set("build_msg_id", build_msg_id, session_id=session_id)
        SessionManager.add_message(
            "system",
            f"Analysis started for '{file_name}'",
            msg_type="build_progress",
            msg_id=build_msg_id,
            progress=0,
            status="Preparing analysis...",
            cancelable=True,
            logs=[],
            session_id=session_id,
        )
    except Exception as exc:
        _fail_setup_before_main_try(exc)
        return

    def _report_progress(pct: int, msg: str = "", detail: str = ""):
        # 3B: 평탄 레거시 키 갱신 폐지. 진행률은 BuildEvent 경로(_report_event)
        # 단일 소스로만 전파된다. 시그니처는 build_pipeline 콜백 호환용으로 유지.
        _ = (pct, msg, detail)

    def _report_event(event: BuildEvent) -> None:
        if not _is_current_build():
            logger.debug(
                "[MAIN] stale build event ignored (session=%s phase=%s)",
                session_id,
                event.phase.value,
            )
            return
        SessionManager.update_build_state(
            event,
            session_id=session_id,
            status_text=event.status or None,
            build_token=worker_build_token,
        )
        if is_terminal(event.phase) or event.phase == BuildPhase.DONE:
            _BUILD_RERUN_LAST.pop(session_id, None)
        else:
            # [FIX] 진행 중 화면 전파: 최소 간격으로 제한된 rerun을 유발한다.
            # 동일 위상 내 세부 % 갱신도 간격이 지나면 다시 그려 긴 추출
            # 구간에서 진행 표시가 멈추지 않는다.
            # Core(SessionManager)는 UI를 모르므로 호출은 여기서 수행한다.
            _request_build_progress_rerun(session_id, event.phase.value)

    def _finalize_cancelled(reason: str) -> None:
        if not _is_current_build():
            return
        build = SessionManager.get_build_state(session_id=session_id)
        if build is None or build.build_token != worker_build_token:
            return
        result = SessionManager.finalize_build_state(
            cancel_build(build), session_id=session_id
        )
        if result.build_token != worker_build_token:
            # Replaced between the identity check and the finalize commit:
            # the replacement's scalars/messages are not this worker's to write.
            return
        _BUILD_RERUN_LAST.pop(session_id, None)
        SessionManager.set("rebuild_cancelled", False, session_id=session_id)
        SessionManager.add_status_log(t("build_cancelled_doc"), session_id=session_id)
        SessionManager.add_message(
            "system",
            t("build_cancelled_doc"),
            msg_type="build_error",
            msg_id=build_msg_id,
            error=reason,
            session_id=session_id,
        )

    try:
        # 토크나이저 워밍업은 부팅 시 _start_tokenizer_warmup()과
        # PipelineBuilder(캐시 미스 경로)가 각각 담당한다. 여기서 중복 생성하면
        # lock 직렬화로 워밍업 스레드가 이중 실행되어, 캐시 히트 부팅에서도
        # 수십 초 대기 로그가 남는다.
        embedder = await ModelManager.get_embedder(embedder_name)
        SessionManager.set("embedder", embedder, session_id=session_id)
        SessionManager.set(
            "embedder_model_name",
            embedder_name or DEFAULT_EMBEDDING_MODEL,
            session_id=session_id,
        )

        # Check cancellation before starting build
        if SessionManager.get("rebuild_cancelled", False, session_id=session_id):
            logger.info(f"[MAIN] Rebuild cancelled by user for session {session_id}")
            _finalize_cancelled(t("build_cancelled_doc"))
            return

        rag_sys = RAGSystem(session_id=session_id)

        # Check cancellation again before expensive build_pipeline call
        if SessionManager.get("rebuild_cancelled", False, session_id=session_id):
            logger.info(f"[MAIN] Rebuild cancelled by user for session {session_id}")
            _finalize_cancelled(t("build_cancelled_by_user"))
            return

        def _is_cancelled() -> bool:
            return bool(
                SessionManager.get("rebuild_cancelled", False, session_id=session_id)
            )

        success_message, cache_used = await rag_sys.build_pipeline(
            file_path=file_path,
            file_name=file_name,
            embedder=embedder,
            on_progress=_report_progress,
            check_cancelled=_is_cancelled,
            on_event=_report_event,
            file_hash=worker_file_hash,
        )

        if not _is_current_build():
            logger.info(
                "[MAIN] stale build completion ignored (session=%s)", session_id
            )
            return

        done_build = SessionManager.get_build_state(session_id=session_id)
        if done_build is None or done_build.build_token != worker_build_token:
            logger.info(
                "[MAIN] stale build completion ignored (session=%s)", session_id
            )
            return
        result = SessionManager.finalize_build_state(
            complete_build(done_build, cache_used=bool(cache_used)),
            session_id=session_id,
        )
        if result.build_token != worker_build_token:
            logger.info(
                "[MAIN] stale build completion ignored (session=%s)", session_id
            )
            return
        _BUILD_RERUN_LAST.pop(session_id, None)
        SessionManager.set("pdf_processed", True, session_id=session_id)
        SessionManager.set("pdf_processing_error", None, session_id=session_id)
        SessionManager.set(
            "doc_stats",
            {
                "file_name": file_name,
                "cache_used": bool(cache_used),
                "embedder": embedder_name,
            },
            session_id=session_id,
        )
        # [COLLECTION] 빌드 성공 시 풀 항목을 ready로 표시한다: 문서 전환 시
        # 리트리버 풀 적중이 보장되어 activate_doc이 리빌드 플래그를 세우지
        # 않는다. 항목이 없는 세션(API 업로드 등)은 no-op(False 반환).
        SessionManager.mark_doc_pool_ready(worker_file_hash, session_id=session_id)
        # 타임라인 진행 메시지 완료 처리 (동일 msg_id)
        SessionManager.add_message(
            "system",
            success_message,
            msg_type="build_progress",
            msg_id=build_msg_id,
            progress=100,
            status=success_message,
            cancelable=False,
            done=True,
            logs=[],
            session_id=session_id,
        )
    except asyncio.CancelledError:
        logger.info(
            f"[MAIN] Rebuild pipeline cancelled mid-build for session {session_id}"
        )
        _finalize_cancelled(t("build_cancelled_async"))
    except Exception as e:
        logger.error(f"Background RAG rebuild error: {e}", exc_info=True)
        if not _is_current_build():
            logger.info("[MAIN] stale build error ignored (session=%s)", session_id)
            return
        error_msg = _build_failure_message(e)
        failed = SessionManager.get_build_state(session_id=session_id)
        if failed is None or failed.build_token != worker_build_token:
            logger.info("[MAIN] stale build error ignored (session=%s)", session_id)
            return
        result = SessionManager.finalize_build_state(
            fail_build(failed, error_msg), session_id=session_id
        )
        if result.build_token != worker_build_token:
            logger.info("[MAIN] stale build error ignored (session=%s)", session_id)
            return
        _BUILD_RERUN_LAST.pop(session_id, None)
        SessionManager.set("rebuild_error", error_msg, session_id=session_id)
        SessionManager.set("pdf_processing_error", error_msg, session_id=session_id)
        SessionManager.set("pdf_processed", False, session_id=session_id)
        SessionManager.add_message(
            "system",
            "Error during document analysis",
            msg_type="build_error",
            msg_id=build_msg_id,
            error=error_msg,
            session_id=session_id,
        )
        # Reuse the build message id so the next attempt replaces this bubble
        # instead of leaving a second, stale error in the timeline.
        SessionManager.add_message(
            "assistant",
            error_msg,
            msg_type="build_error",
            msg_id=build_msg_id,
            session_id=session_id,
        )
    finally:
        # Only the worker that still owns the current BuildState may clear the
        # shared build flag / throttle marker. A stale worker must not unfreeze
        # or re-render the newer build.
        if _is_current_build():
            SessionManager.set("is_building_rag", False, session_id=session_id)
            _BUILD_RERUN_LAST.pop(session_id, None)


async def _bg_update_qa_chain(
    session_id: str, *, expected_generation: int | None = None
) -> None:
    """[Background Task] 문서 인덱싱은 유지한 채 LLM(QA Chain)만 비동기 작업 스레드에서 교체합니다.

    The generation captured at dispatch guards every write: if the user
    resets the session or starts a new conversation while the model loads,
    this stale worker must not resurrect llm/logs/messages in the fresh
    session, nor clear a newer swap's is_swapping_model flag.
    """
    from core.model_loader import load_llm
    from core.session import SessionManager

    if expected_generation is None:
        expected_generation = SessionManager.get_session_generation(session_id)

    def _is_current_generation() -> bool:
        return SessionManager.get_session_generation(session_id) == expected_generation

    SessionManager.set_session_id(session_id)
    if not _is_current_generation():
        logger.info("[MAIN] stale QA swap worker ignored (session=%s)", session_id)
        return
    SessionManager.set("is_swapping_model", True, session_id=session_id)
    # Record flag ownership by generation: a stale worker finishing after a
    # reset must still release its own flag when no newer swap took over,
    # but must never clear a newer swap's flag.
    SessionManager.set("swap_generation", expected_generation, session_id=session_id)

    def _swap_sync() -> None:
        if not _is_current_generation():
            return
        selected_model = SessionManager.get(
            "last_selected_model", session_id=session_id
        )
        try:
            SessionManager.add_status_log(
                "Switching inference model...", session_id=session_id
            )
            model_name = str(selected_model or DEFAULT_OLLAMA_MODEL)
            llm = load_llm(model_name)
            if not _is_current_generation():
                return
            SessionManager.set("llm", llm, session_id=session_id)
            SessionManager.set("llm_model_name", model_name, session_id=session_id)
            SessionManager.add_status_log(
                "Inference model switched", session_id=session_id
            )
        except Exception as e:
            error_msg = "답변 생성 모델을 변경하는 중 오류가 발생했습니다."
            logger.error(f"QA 업데이트 실패: {e}", exc_info=True)
            if _is_current_generation():
                SessionManager.add_status_log(error_msg, session_id=session_id)
                SessionManager.add_message(
                    "assistant",
                    error_msg,
                    msg_type="build_error",
                    session_id=session_id,
                )
        finally:
            if _is_current_generation():
                SessionManager.set(
                    "rag_build_complete_flag", True, session_id=session_id
                )

    try:
        await asyncio.to_thread(_swap_sync)
    finally:
        if (
            SessionManager.get("swap_generation", None, session_id=session_id)
            == expected_generation
        ):
            SessionManager.set("is_swapping_model", False, session_id=session_id)


def _post_upload_error(error_msg: str, session_id: str | None = None) -> None:
    """업로드 검증 실패를 타임라인 메시지로 전달합니다 (메인 레벨 요소 삽입 금지).

    on_file_upload는 _render_app_layout보다 먼저 실행되므로 st.error(...)는
    메인 블록 상단(두 컬럼 위)에 렌더되어 채팅 스크롤러를 아래로 밀어낸다.
    실패 메시지는 세션 상태에 기록하고 chat 컬럼 내부의 타임라인 fragment가
    렌더링하도록 해 레이아웃을 그대로 유지한다. (QA-실패 패턴과 동일)
    """
    from core.session import SessionManager

    sid = session_id or SessionManager.get_session_id()
    # error_msg는 이미 "❌ " 접두사를 포함하므로 중복해서 붙이지 않는다.
    SessionManager.add_status_log(error_msg, session_id=sid)
    SessionManager.add_message(
        "assistant",
        error_msg,
        msg_type="build_error",
        session_id=sid,
    )


if __name__ == "__main__":
    main()
