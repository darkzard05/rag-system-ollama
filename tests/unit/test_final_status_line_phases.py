"""Final phase caption inference for completed turns.

Behavior under test: _final_status_line marks Search done whenever
Evidence is done (citations present or an evidence step emitted),
including the query-cache-hit path that skips the retrieval node.
A general turn with no evidence keeps Search unchecked, and a turn
with no signal at all renders no caption.
"""

from ui.components.chat import _final_status_line

CITATIONS = [{"page": 1, "doc_id": "d"}]
METRICS = {"total_time": 0.01}


def test_cache_hit_turn_renders_all_phases_done() -> None:
    line = _final_status_line(["답변 설계 및 생성 중..."], CITATIONS, METRICS)

    assert line.count("✓") == 3


def test_full_run_renders_all_phases_done() -> None:
    steps = [
        "관련 지식 검색 중...",
        "문서 관련성 검증 중...",
        "답변 설계 및 생성 중...",
    ]
    line = _final_status_line(steps, CITATIONS, METRICS)

    assert line.count("✓") == 3


def test_general_turn_without_evidence_keeps_search_unchecked() -> None:
    line = _final_status_line(["답변 설계 및 생성 중..."], [], METRICS)

    assert line.count("✓") == 1


def test_no_signal_renders_no_caption() -> None:
    assert _final_status_line([], [], {}) == ""
    assert _final_status_line(None, None, None) == ""
