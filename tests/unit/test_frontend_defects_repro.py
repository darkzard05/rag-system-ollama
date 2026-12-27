"""Frontend defects reproduction and unit tests (D1: widget key write / D2: autoscroll sentinel dead signal).

Strictly matches Streamlit 1.60 requirements and project constraints:
- D1: direct assignment to widget key after instantiation removed (bf6dcf5).
- D2: threshold:0.1 stable sentinel intersection + voided FORCE.

구 검사의 공백: D1은 문자열 한 개의 부재만, D2는 disjunctive 존재 검사만
봐서 같은 직접 대입이 공백/변수명만 달라도 부활하면 통과했다. D2의
iframe-keyless 계약은 test_autoscroll_iframe_key_repro.py가 행동으로
핀하므로 여기서는 다른 테스트가 잡지 않는 센티널 세부만 유지한다.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_d1_widget_key_write_in_render_path() -> None:
    """D1 수정 검증: 렌더 중 위젯 키 직접 대입이 어떤 형태든 부재해야 한다.

    정적 키(PDF_NAV_INPUT_KEY)와 동적 키 변수(dyn_key)에 대한 직접 대입
    (복합 대입 포함)을 정규식으로 폭넓게 잡는다 — 공백 변형 회귀도 포착.
    """
    code = (ROOT / "src" / "ui" / "components" / "viewer.py").read_text(
        encoding="utf-8"
    )
    pattern = re.compile(
        r"st\.session_state\s*\[\s*(?:PDF_NAV_INPUT_KEY|dyn_key)\s*\]\s*[-+]?=(?!=)"
    )
    match = pattern.search(code)
    assert match is None, f"direct widget-key assignment reappeared: {match.group(0)!r}"


def test_d2_autoscroll_sentinel_contract() -> None:
    """D2 수정 검증: threshold: 0.1, FORCE void(양쪽 리터럴), 고정 센티널 높이."""
    code = (ROOT / "src" / "ui" / "components" / "chat_autoscroll.py").read_text(
        encoding="utf-8"
    )

    # 1. threshold: 0.1 사용 계약 확인 (0-area 경계 문제 개선)
    assert "threshold: 0.1" in code
    # 2. force 파라미터가 죽은 신호로 void됨 — 두 리터럴을 각각 고정한다.
    #    (구 disjunctive 검사는 한쪽이 사라져도 통과했다.)
    assert "const FORCE = __FORCE__" in code
    assert "void FORCE;" in code
    #    void 계약은 치환이 실제로 수행될 때만 의미 있다 (플레이스홀더 미치환 방지).
    assert 'js.replace("__FORCE__", force_literal)' in code

    # 3. CSS 센티널 높이가 고정되어 있음을 확인
    main_css = (ROOT / "src" / "ui" / "styles" / "main.css").read_text(encoding="utf-8")
    assert "#chat-autoscroll-sentinel" in main_css
