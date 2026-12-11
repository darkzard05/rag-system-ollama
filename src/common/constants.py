"""
애플리케이션 전체에서 사용되는 상수를 정의하는 모듈.

Enum 기반으로 관리하여 IDE 자동완성과 타입 검사를 지원합니다.
"""

import re
from enum import IntEnum
from pathlib import Path

# 프로젝트 루트: src/common/constants.py → 루트 (config.py의 PROJECT_ROOT와 동일 공식)
# CWD와 무관하게 항상 루트 기준으로 해석되도록 절대경로를 사용합니다.
_PROJECT_ROOT = Path(__file__).parent.parent.parent


# 모듈 레벨 상수 (IntEnum 외부에서 직접 import 가능)
MAX_MESSAGE_HISTORY = 100

# T8 계약: 세션별 grade 결정 메모 키. pipeline_builder(무효화)와
# core.graph._grade(저장)가 공유하는 단일 정의 (순환 import 방지를 위해
# 이 leaf 모듈에 위치).
GRADE_MEMO_KEY = "grade_decision_memo"

# 참고문헌 섹션 판정 단일 진원: 섹션명 자체가 references/bibliography일
# 때만 본문 섹션("Reference Frame Transformation" 등)을 참고문헌으로
# 오인하지 않는다 (round-5 interrogate pin).
REFERENCE_SECTION_PATTERN = re.compile(
    r"^\s*(?:\d+\s*[.)]\s*)?(?:references?|bibliography|참고문헌)[\s.:–—-]*\d*[\s.:–—-]*$",
    re.IGNORECASE,
)


def is_reference_section(section: str) -> bool:
    """섹션명이 그 자체로 참고문헌 섹션인지 (번호/마침표 접두사 허용)."""
    return bool(REFERENCE_SECTION_PATTERN.match(section or ""))


class ChunkingConstants(IntEnum):
    """문서 청킹 관련 상수"""

    # 의미론적 분할 (Semantic Chunking)
    MAX_HARD_SPLIT_LEN = 1500
    MIN_MERGE_LEN = 30
    SIMILARITY_MERGE_THRESHOLD = 92  # 0.92 * 100 (IntEnum이므로 정수로 관리)


class StringConstants:
    """문자열 상수"""

    # 페이지 설정
    PAGE_TITLE = "RAG Chatbot"
    LAYOUT = "wide"

    # 파일 설정
    MAX_FILE_SIZE_MB = 50


class FilePathConstants:
    """파일 경로 관련 상수 (모두 프로젝트 루트 기준 절대경로)"""

    # 로그 디렉터리 — CWD와 무관하게 항상 <루트>/logs/로 수렴
    LOG_FILE = _PROJECT_ROOT / "logs" / "app.log"

    # 캐시 디렉터리는 config.yml에서 로드하므로 여기서는 정의하지 않음

    # [추가] 전용 임시 디렉터리
    TEMP_DIR = _PROJECT_ROOT / "data" / "temp"
