"""
FastAPI 애플리케이션에서 OpenAPI 스펙(docs/api/openapi.json)을 추출하는 스크립트입니다.
CI/CD 파이프라인에서 문서 자동화에 사용됩니다.

출력은 셸 리디렉션 인코딩에 의존하지 않도록 스크립트가 UTF-8(BOM 없음, LF)로
파일에 직접 기록합니다. Windows PowerShell의 ``>`` 리디렉션은 기본 UTF-16
LE(BOM)로 인코딩하며, 이 파일이 UTF-16이 된 원인이다.
"""

import json
import logging
import sys
from pathlib import Path

# 모든 로깅 비활성화 (표준 출력 오염 방지)
logging.disable(logging.CRITICAL)

# 저장소 루트 (scripts/maintenance/ 의 2단계 상위)
ROOT_DIR = Path(__file__).resolve().parents[2]

# src 디렉토리를 경로에 추가 — 저장소 루트/src여야 한다.
# (이전 코드는 parent.parent로 scripts/src를 가리켜 존재하지 않는 경로를
#  추가했고, 그 결과 api 모듈 import가 실패했다.)
sys.path.append(str(ROOT_DIR / "src"))

from api.api_server import app

# 내보내기 대상 파일 — 이 스크립트가 단 하나의 생성자
OUTPUT_PATH = ROOT_DIR / "docs" / "api" / "openapi.json"


def export_openapi() -> None:
    """OpenAPI 스펙을 UTF-8 JSON(BOM 없음, LF)으로 OUTPUT_PATH에 직접 기록합니다.

    ``print`` 후 셸 리디렉션 대신 파일에 직접 써서 인코딩을 결정론적으로 만든다.
    """
    openapi_schema = app.openapi()
    text = json.dumps(openapi_schema, indent=2, ensure_ascii=False)
    OUTPUT_PATH.write_bytes((text + "\n").encode("utf-8"))
    print(f"wrote {OUTPUT_PATH} ({len(text)} chars, UTF-8)")


if __name__ == "__main__":
    export_openapi()
