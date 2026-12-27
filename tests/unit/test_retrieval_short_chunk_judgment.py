"""Short-chunk 헤더/본문 판단 계약 핀 — ``_is_informative_short``.

``test_context_min_len.py``는 필터(``_filter_min_section_len``) 수준의 형태만
핀한다. 헤더/본문 판단 수정 3건이 직접 핀 없이 릴리스된 클래스:

- ``9a3090c`` "judge short chunks by the body after leading headers":
  선두 헤더 라인 제거 후 본문 판단 — pre-fix는 "# Results\\n671B"를 헤더
  프리픽스만으로 드롭했다.
- ``63567c2`` "treat numbering and Korean title words as header words":
  same-line 청크에서 한글/번호 제목 단어도 제목 단어로 처리 — pre-fix는
  "# 실험 결과" 같은 헤더-only 파편을 한글 단어 존재로 보존했다.
- ``22e0ee7`` "judge same-line header-plus-answer by their body": 대조
  케이스( same-line 답 보존)를 여기에 직접 핀한다.
"""

from core.graph._retrieval import _is_informative_short


def test_multiline_header_prefix_body_is_judged() -> None:
    """9a3090c: 선두 헤더 라인이 여러 줄이어도 그 뒤 본문으로 판단한다.

    pre-fix(9a3090c^): 선두 헤더 매칭만으로 드롭 → 본문 답 vanished.
    """
    assert _is_informative_short("# Results\n671B") is True
    assert _is_informative_short("## A\n## B\nCM3") is True
    assert _is_informative_short("# Results\n\n671B") is True
    # 헤더-only 파편(본문 없음)은 계속 드롭된다.
    assert _is_informative_short("# Results\n") is False
    assert _is_informative_short("# Experimental Results") is False


def test_same_line_korean_header_words_are_skipped() -> None:
    """63567c2: 한글 제목 단어는 제목 단어 — 헤더-only 파편은 드롭.

    pre-fix(63567c2^): 한글 단어가 제목 단어로 인식되지 않아 "# 실험 결과"가
    의미 있는 한글 단어로 보존됐다.
    """
    assert _is_informative_short("# 실험 결과") is False
    assert _is_informative_short("# 방법론") is False


def test_same_line_numbering_header_words_are_skipped() -> None:
    """63567c2: 번호 제목 단어("2", "3." 등 단일 단계 번호)도 제목 단어다.

    pre-fix(63567c2^): 번호 단어가 제목 단어로 인식되지 않아 헤더-only
    파편이 숫자 존재로 보존됐다.
    """
    assert _is_informative_short("# 2 METHOD") is False
    assert _is_informative_short("# 3. 실험") is False


def test_same_line_answers_after_title_words_are_kept() -> None:
    """과도 수정 방지: 제목 단어 뒤 답(숫자/소문자 단어)이 남으면 보존한다."""
    assert _is_informative_short("# 실험 결과 671B") is True
    assert _is_informative_short("# 2.3 METHOD 1.76T") is True
    # 22e0ee7 대조: same-line header+answer(소문자 꼬리 토큰) 보존.
    assert _is_informative_short("# Results accuracy") is True
