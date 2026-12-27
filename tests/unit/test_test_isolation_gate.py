"""테스트 격리 오너 게이트 — conftest가 전역 레지스트리 리셋을 소유한다.

클래스: 테스트가 프로덕션 전역 레지스트리를 격리 없이 직접 변경해 순서
의존 실패를 만들었다. 실제 발생 사례:

- ``3992d3d``: 스레드 2개가 key0..key499 네임스페이스를 공유 (부하된 CI
  러너에서만 재현되는 테스트 경쟁).
- ``test_ownership.py``: 로컬 teardown 픽스처가 일부 레지스트리만 클리어
  (다른 파일은 클리어조차 안 함) → 인접 auth 테스트가 순서에 의존.
- ``test_embedding_token_count_cache.py``: 모듈 글로벌을 복원 없이 직접
  변경 + 고정 ``sleep(0.3)`` 경쟁.

``tests/unit/conftest.py``의 autouse 픽스처가 격리의 단일 오너다. 이 게이트
는 오버십 레지스트리가 거기서 리셋되는지, 그리고 리셋 헬퍼가 autouse
픽스처에 배선되는지 고정한다 — 픽스처 삭제/미배선이 CI에서 실패해야,
수 주 뒤 플래키 실패로 재등장하지 않는다.
"""

from __future__ import annotations

import ast
from pathlib import Path

_CONFTEST = Path(__file__).resolve().parent / "conftest.py"

# 오버십 대상: API 소유권 레지스트리 3종 + prewarm 레지스트리 대표부
# (prewarm 전체 목록은 conftest가 소유하며, 여기서는 침묵 삭제 방지 표본).
_REQUIRED_RESETS = {
    "_session_owners",
    "_file_owners",
    "_pending_file_binds",
    "_ACTIVE_PLANS",
    "_PREWARM_SESSION_SEQ",
}


def _autouse_reset_wiring() -> tuple[set[str], set[str]]:
    """(autouse 픽스처가 호출하는 리셋 헬퍼가 clear하는 이름들, 배선된 헬퍼 이름)."""
    tree = ast.parse(_CONFTEST.read_text(encoding="utf-8"))

    autouse_helpers: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        is_autouse_fixture = any(
            isinstance(dec, ast.Call)
            and isinstance(dec.func, ast.Attribute)
            and dec.func.attr == "fixture"
            and any(
                kw.arg == "autouse"
                and isinstance(kw.value, ast.Constant)
                and kw.value.value is True
                for kw in dec.keywords
            )
            for dec in node.decorator_list
        )
        if not is_autouse_fixture:
            continue
        for sub in ast.walk(node):
            if (
                isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Name)
                and sub.func.id.startswith("_clear_")
            ):
                autouse_helpers.add(sub.func.id)

    cleared: set[str] = set()
    for node in ast.walk(tree):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "clear"
        ):
            continue
        # conftest 전체의 clear 대상 이름을 수집한다 (헬퍼/픽스처 구분 없이) —
        # 리셋 대상 누락 검사용이며, 배선 여부는 아래 테스트가 검사한다.
        holder = node.func.value
        if isinstance(holder, ast.Attribute):
            cleared.add(holder.attr)
        elif isinstance(holder, ast.Name):
            cleared.add(holder.id)
    return cleared, autouse_helpers


def test_conftest_clears_known_global_registries() -> None:
    cleared, _helpers = _autouse_reset_wiring()
    missing = _REQUIRED_RESETS - cleared
    assert not missing, (
        "tests/unit/conftest.py must clear these global registries between "
        f"tests (single owner of unit-test isolation): {sorted(missing)}"
    )


def test_reset_helpers_are_wired_into_autouse_fixtures() -> None:
    """리셋 헬퍼 정의만 있고 autouse 픽스처 미배선(침묵 무력화)을 차단한다."""
    _cleared, helpers = _autouse_reset_wiring()
    assert "_clear_ownership_registries" in helpers, (
        "_clear_ownership_registries must be called from an autouse fixture"
    )
    assert "_clear_prewarm_registries" in helpers, (
        "_clear_prewarm_registries must be called from an autouse fixture"
    )
