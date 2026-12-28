"""Finish-tail timing contracts (drain vs finalize split measurement).

Behavior lives in the real functions, not in test-local copies:

- ``_drain_hydration_tasks`` (concurrent drain, straggler cancel on
  timeout, failure counting) is pinned in ``test_cache_fireforget_drain.py``;
  this file no longer re-tests stdlib ``asyncio.wait_for`` semantics.
- The finalize cache-hit predicate is single-owned (``_docs_have_coords``);
  the test calls the production function instead of copying the expression.
- ``[PERF]`` span names/formats are machine-consumed contracts:
  ``scripts/measure_tail.py`` ``SPAN_RE`` reports every ``[PERF] X took Ns``
  span (and explicitly reads the ``live persist`` key), and
  ``scripts/measure_stream_to_citation_gap.py`` ``PDF_META_RE`` parses the
  pdf-finalize line. The parity tests below tie producer format literals to
  the consumer regexes (AST-extracted), so renaming either side fails.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

_PERF_FILES = (
    "src/core/rag_core.py",
    "src/api/stream_pipeline.py",
    "src/ui/components/streaming.py",
    "src/ui/components/chat.py",
    "src/ui/components/chat_references.py",
)


def _src(path: str) -> str:
    return (ROOT / path).read_text(encoding="utf-8")


# --- helpers: producer/consumer literal extraction ----------------------------


def _perf_format_literals(path: str) -> list[str]:
    """Extract every string literal containing a ``[PERF]`` span from a source."""
    tree = ast.parse(_src(path))
    out: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not node.args:
            continue
        # Adjacent string literals (implicit concatenation) parse to one
        # Constant, so a plain Constant check covers the multi-line formats.
        arg = node.args[0]
        if not isinstance(arg, ast.Constant) or not isinstance(arg.value, str):
            continue
        if "[PERF]" in arg.value and " took " in arg.value:
            out.append(arg.value)
    return out


def _format_with_sample(fmt: str) -> str:
    """Fill each ``%``-specifier with a sample value of its type."""
    samples = {"s": "True", "d": 3, "f": 1.5}
    args = [samples[t] for t in re.findall(r"%[.\d]*([sdf])", fmt)]
    return fmt % tuple(args)


def _regex_literal(source: str, var_name: str) -> str:
    """Return the regex string literal bound to ``var_name`` (AST, no import)."""
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        if not any(isinstance(t, ast.Name) and t.id == var_name for t in node.targets):
            continue
        if isinstance(node.value, ast.Call) and node.value.args:
            return str(ast.literal_eval(node.value.args[0]))
    raise AssertionError(f"{var_name} not found in script source")


# --- cache-hit predicate: single owner, called not copied ---------------------


def test_cache_hit_predicate_is_single_owned_and_called() -> None:
    """finalize 적중 판정은 오너 함수가 소유하고 호출 지점은 식을 복제하지 않는다."""
    from ui.components.streaming import _docs_have_coords

    class _Doc:
        def __init__(self, metadata: dict[str, object]) -> None:
            self.metadata = metadata

    assert _docs_have_coords([_Doc({"page_coords": [{"page": 1}]})]) is True
    assert _docs_have_coords([_Doc({"word_coords": [[1, 2]]})]) is True
    assert _docs_have_coords([_Doc({})]) is False
    assert _docs_have_coords([]) is False
    # dict 양식 payload도 오너 get_doc_metadata로 인식된다 — 예전의
    # getattr-only inline 사본은 dict 문서를 조용히 좌표 없음(False)으로
    # 드리프트시켰다 (test_doc_field_extraction_gate.py 가 사본 형태를 거부).
    assert _docs_have_coords([{"metadata": {"page_coords": [{"page": 1}]}}]) is True
    assert _docs_have_coords([{"metadata": {}}]) is False

    src = _src("src/ui/components/streaming.py")
    assert "_cache_hit = _docs_have_coords(documents)" in src
    # 단일 오너: coord 식의 두 번째 사본(인라인 재리터럴)이 있으면 드리프트 신호.
    assert src.count('.get("page_coords")') == 1


# --- drain: straggler cancel is pinned in test_cache_fireforget_drain.py ------


def test_hydration_drain_span_is_consumer_parseable() -> None:
    """드레인 span이 measure_tail의 SPAN_RE로 파싱 가능한 형태인지 검증한다.

    waited=/skipped_cache_hit= 필드는 진단용 상세라 계약이 아니다 (소비
    스크립트가 읽지 않는다) — span 이름과 ``took Ns`` 형태만 소비 계약이다.
    """
    span_re = re.compile(_regex_literal(_src("scripts/measure_tail.py"), "SPAN_RE"))
    drain_formats = [
        f for f in _perf_format_literals("src/core/rag_core.py") if "drain" in f
    ]
    assert drain_formats, "producer에 드레인 span이 없다"
    for fmt in drain_formats:
        match = span_re.search(_format_with_sample(fmt))
        assert match, f"SPAN_RE가 드레인 span을 파싱 못 한다: {fmt!r}"
        assert match.group(1) == "hydration drain"


def test_no_shield_in_drain() -> None:
    text = _src("src/core/rag_core.py")
    assert "asyncio.shield(t)" not in text
    assert "asyncio.shield" not in text


# --- finalize/persist spans: producer ↔ consumer parity ------------------------


def _consumed_span_fragments() -> set[str]:
    """소비 스크립트가 읽는 span 이름/프래그먼트를 소스에서 추출한다.

    - ``scripts/measure_tail.py``: ``*.spans.get("<name>", ...)`` exact 키
    - ``scripts/measure_stream_to_citation_gap.py``: ``_max("<fragment>")``
      부분 일치 키
    수동 동기화 목록을 두지 않고 소비자 소스 자체가 목록이다.
    """
    fragments: set[str] = set()
    tail_tree = ast.parse(_src("scripts/measure_tail.py"))
    for node in ast.walk(tail_tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "get"
            and isinstance(node.func.value, ast.Attribute)
            and node.func.value.attr == "spans"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            fragments.add(node.args[0].value)
    gap_tree = ast.parse(_src("scripts/measure_stream_to_citation_gap.py"))
    for node in ast.walk(gap_tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "_max"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            fragments.add(node.args[0].value)
    return fragments


def test_consumed_perf_spans_are_producer_parseable() -> None:
    """소비 스크립트가 읽는 모든 span 이름이 프로듀서에서 파싱 가능한 형태로
    emitted되어야 한다 — 리네임/형태 깨짐이 양쪽 중 한쪽만의 변경으로
    발생해도 실패한다 (소비 측 0.0 폴백은 조용한 측정 공백이다).

    하이픈/콜론 span(rerun-wall, join-block, post-content stall 등)은 어떤
    스크립트도 읽지 않는 대인 진단용이라 SPAN_RE 계약 밖에 있다.
    """
    # measure_tail이 읽지만 프로듀서가 설계상 내보내지 않는 키: st.rerun의
    # in-process span은 항상 ~0 (스크립트 docstring이 인정한 설계 한계,
    # honest signal은 rerun_requested).
    exempt = {"rerun"}

    fragments = _consumed_span_fragments()
    # non-vacuity control: 추출이 침묵히 비면 계약 검사가 무의미해진다.
    assert {"live persist", "finalize", "recompute", "hydration", "pdf finalize"} <= (
        fragments
    ), f"소비 스크립트에서 기대한 span 키가 추출되지 않음: {sorted(fragments)}"

    span_re = re.compile(_regex_literal(_src("scripts/measure_tail.py"), "SPAN_RE"))
    captured: set[str] = set()
    for path in _PERF_FILES:
        for fmt in _perf_format_literals(path):
            match = span_re.search(_format_with_sample(fmt))
            if match:
                captured.add(match.group(1))

    missing = {
        fragment
        for fragment in fragments - exempt
        if not any(fragment in name for name in captured)
    }
    assert not missing, (
        f"소비되는 span 프래그먼트가 SPAN_RE로 파싱 가능한 프로듀서 span에 "
        f"없다: {sorted(missing)} (captured: {sorted(captured)})"
    )


def test_pdf_finalize_logs_match_consumer_regex() -> None:
    """finalize 로그가 measure_stream_to_citation_gap의 PDF_META_RE와 정합이다.

    ``cache_hit``/``prewarmed`` 캡처 순서까지 소비자 정규식이 요구하는
    형태인지 검증한다 (리네임/재배열은 스크립트를 조용히 깨뜨린다).
    """
    consumer = _regex_literal(
        _src("scripts/measure_stream_to_citation_gap.py"), "PDF_META_RE"
    )
    pattern = re.compile(consumer, re.IGNORECASE)
    finalize_formats = [
        f
        for f in _perf_format_literals("src/ui/components/streaming.py")
        if "pdf finalize took" in f
    ]
    assert finalize_formats, "producer에 finalize span이 없다"
    for fmt in finalize_formats:
        match = pattern.search(_format_with_sample(fmt))
        assert match, f"PDF_META_RE가 finalize span을 파싱 못 한다: {fmt!r}"
        assert match.group(1), f"cache_hit 캡처 실패: {fmt!r}"
        assert match.group(2), f"prewarmed 캡처 실패: {fmt!r}"


def test_tail_gates_keep_reviewed_design_decisions() -> None:
    """툴팁 스캔 로그 부재 + 참조 목록이 tail 확정을 담당 (리뷰 결정 사항)."""
    chat_src = _src("src/ui/components/chat.py")
    # 단순안: 툴팁 스캔 로그는 삭제되고 참조 목록이 tail 확정을 담당한다.
    assert "[PERF] tooltip scan took" not in chat_src
    assert "render_reference_list" in chat_src


def test_citation_phase_reports_progress() -> None:
    from ui.strings import UI_STRINGS, set_lang, t

    text = _src("src/ui/components/streaming_core.py")
    # 상태 문구는 t("status_citation_cleanup") 경유 (하드코딩 금지).
    assert 't("status_citation_cleanup")' in text
    set_lang("ko")
    try:
        assert t("status_citation_cleanup") in UI_STRINGS["ko"].values()
        assert "인용 정리 중" in t("status_citation_cleanup")
    finally:
        set_lang("en")
    assert "def closed" in _src("src/common/final_answer.py")
    assert "raw_json_extractor.closed" in text
