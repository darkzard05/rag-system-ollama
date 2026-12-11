"""utils.py — 프로젝트 공용 유틸리티 단일 진원 (Phase 1A 병합).

구 도메인 유틸 5개 모듈을 흡수했다:
- 해시(``fast_hash``/``doc_stable_id``/``compute_file_hash``): 본 모듈 직접 정의
- Streamlit 캐시 래퍼(``safe_cache_data``/``safe_cache_resource``): 본 모듈 직접 정의
- PDF 주석/툴팁(``extract_annotations_from_docs`` 등): 본 모듈 직접 정의
- 텍스트 유틸: ``common.text_utils`` 가 진원, 본 모듈은 하위 호환 재수출
- 백그라운드 워커: ``common.async_worker`` 가 진원, 본 모듈은 하위 호환 재수출

구경로는 순수 re-export shim으로 유지한다
(Phase 1 only, Task10에서 제거).
"""

import contextlib
import hashlib
import logging
import math
import os
import re
import time
from pathlib import Path
from typing import Any

import streamlit as st

from common.async_worker import run_in_background_worker
from common.pdf_utils import open_pdf_document
from common.text_utils import (
    count_tokens_rough,
    normalize_latex_delimiters,
    preprocess_text,
    strip_context_tokens,
)

logger = logging.getLogger(__name__)


def fast_hash(text: str, length: int = 16) -> str:
    """
    보안이 필요 없는 단순 식별용 고속 해시 함수.
    SHA256보다 훨씬 빠른 MD5를 사용하고 결과 길이를 조절합니다.
    """
    if not text:
        return "0" * length
    if isinstance(text, bytes):
        text = text.decode(errors="ignore")
    elif not isinstance(text, str):
        text = str(text)
    # usedforsecurity=False: 보안 진단 도구(Bandit 등)에 이 해시가
    # 암호화나 보안 목적으로 사용되지 않음을 알립니다.
    return hashlib.md5(text.encode(errors="ignore"), usedforsecurity=False).hexdigest()[
        :length
    ]


def doc_stable_id(
    doc: Any,
    *,
    page_content_key: str = "page_content",
) -> str:
    """문서의 안정 식별자(doc_id 메타 우선, 없으면 page_content 해시)를 반환합니다.

    ``Document`` 객체와 ``dict``(``{page_content, metadata}``) 를 모두 지원합니다.
    안정 키는 ``metadata.get("doc_id")`` 를 우선 사용하고, 없으면
    ``fast_hash(page_content)`` 로 계산합니다. 반환값은 항상 ``str`` 입니다.
    """
    if isinstance(doc, dict):
        meta = doc.get("metadata", {}) or {}
        content = doc.get(page_content_key, "") or ""
    else:
        meta = getattr(doc, "metadata", None) or {}
        content = getattr(doc, page_content_key, "") or ""
    if not isinstance(meta, dict):
        meta = {}
    doc_id = meta.get("doc_id")
    if doc_id is not None:
        return str(doc_id)
    # Identical wording on two pages is two different chunks. Hashing only the
    # text merges them into one retrieved document, so include the page.
    # The source FILENAME is deliberately excluded (round-10 pin): the same
    # bytes uploaded under a different name (other session) must keep the
    # same stable id, or query-cache replay serves foreign citation ids.
    location = "|".join(
        str(meta[key]) for key in ("page",) if meta.get(key) is not None
    )
    return fast_hash(f"{location}|{content}" if location else str(content))


_DOC_TOKEN_PREFIX = re.compile(r"^doc\s*:\s*", re.IGNORECASE)
_DOC_TOKEN_TRAILING = re.compile(r"[\]\"'”’,\s]")
_CITATION_ID_ALIASES = ("doc_id", "document_id", "docId", "doc_index", "id", "doc")
_CITATION_ANCHOR_ALIASES = ("anchor", "text_span", "quote", "span", "keyword", "text")


def normalize_doc_id_token(value: Any) -> Any:
    """``[doc:<id>]`` / ``doc:<id>`` 표기에서 안정 ID 토큰만 남긴다.

    소형 LLM 은 프롬프트의 ``[doc:<id>]`` 토큰을 doc_id 값이나 객체 키로
    그대로 복사하는 경우가 많고, 드물게 곱은따옴표(``”``)·꼬리 구두점을
    섞기도 한다. 문자열에 ``doc:`` 접두사가 있을 때만 토큰을 추출하며,
    그 외 타입/문자열은 그대로 둔다(멤버십 검증은 호출자가 수행).
    """
    if not isinstance(value, str):
        return value
    text = value.strip()
    unwrapped = text.lstrip("[\"'` ")
    prefixed = _DOC_TOKEN_PREFIX.match(unwrapped)
    if prefixed is None:
        return text
    remainder = unwrapped[prefixed.end() :]
    token = _DOC_TOKEN_TRAILING.split(remainder, maxsplit=1)[0]
    return token or text


def coerce_citation_mapping(cit: Any) -> Any:
    """LLM 인용 객체의 흔한 스키마 이탈을 정규화한다.

    지원 형태:
    - ``{"doc_id": "<id>", "anchor": "..."}`` (정상 스키마)
    - ``{"doc:<id>": "<anchor>"}`` — ``[doc:<id>]`` 토큰이 객체 키로 승격된 형태
    - ``{"doc_id": "doc:<id>"}`` / ``{"doc_id": "[doc:<id>]"}`` — 토큰이 값에 섞인 형태
    - ``{"id"|"document_id"|"doc": ...}`` 별칭 키

    ``dict`` 가 아니거나 식별자를 찾지 못하면 원본을 그대로 반환한다.
    fail-closed 경계(멤버십 검증)는 호출자가 유지한다 — 여기서는 형태만 본다.
    """
    if not isinstance(cit, dict):
        return cit
    item = dict(cit)

    doc_id: Any = None
    for key in _CITATION_ID_ALIASES:
        value = item.get(key)
        if value is not None and value != "":
            doc_id = item.pop(key)
            break

    anchor = ""
    if doc_id is None:
        # `[doc:<id>]`/`doc:<id>` 토큰이 객체 키로 승격된 형태를 복원한다.
        for key in list(item):
            token = normalize_doc_id_token(key)
            if token == key.strip():
                continue
            doc_id = token
            value = item.pop(key)
            if isinstance(value, str):
                anchor = value.strip()
            break

    if doc_id is None:
        return cit

    if not anchor:
        for key in _CITATION_ANCHOR_ALIASES:
            value = item.get(key)
            if isinstance(value, str) and value.strip():
                anchor = value.strip()
                break

    return {**item, "doc_id": normalize_doc_id_token(doc_id), "anchor": anchor}


def compute_file_hash(
    file_path: str,
    *,
    data: bytes | None = None,
    algorithm: str = "sha256",
) -> str:
    """파일 또는 바이트 데이터의 해시를 계산합니다. (R: Group 4 중복 통합)

    ``document_processor.compute_file_hash`` 와 ``cache_security`` 의
    ``compute_file_hash`` 를 단일 구현으로 통합한 공용 함수입니다.

    - ``data`` 가 주어지면 파일을 읽지 않고 해당 바이트를 해시합니다.
    - ``algorithm`` 은 ``hashlib.new`` 가 지원하는 알고리즘 이름입니다.
    - 두 기존 구현의 안전 계약을 모두 유지합니다:
      파일이 존재하지 않으면 ``FileNotFoundError`` 를, 그 외 I/O/해시 오류는
      ``""`` (빈 문자열) 을 반환합니다.
    """
    try:
        hasher = hashlib.new(algorithm)
        if data is not None:
            hasher.update(data)
            return hasher.hexdigest()
        with open(file_path, "rb") as f:
            while chunk := f.read(8192):
                hasher.update(chunk)
        return hasher.hexdigest()
    except FileNotFoundError:
        raise
    except OSError as e:
        logger.error(f"파일 해시 계산 실패 ({file_path}): {e}")
        return ""


def safe_cache_data(func=None, **kwargs):
    """Streamlit 런타임이 있을 때만 cache_data를 적용하고, 없으면 원본 함수를 반환합니다."""
    if func is None:
        return lambda f: safe_cache_data(f, **kwargs)

    try:
        if st.runtime.exists():
            return st.cache_data(**kwargs)(func)
    except Exception:
        logger.debug(
            "Streamlit cache_data unavailable; using uncached func", exc_info=True
        )
    return func


def safe_cache_resource(func=None, **kwargs):
    """Streamlit 런타임이 있을 때만 cache_resource를 적용하고, 없으면 원본 함수를 반환합니다."""
    if func is None:
        return lambda f: safe_cache_resource(f, **kwargs)

    try:
        if st.runtime.exists():
            return st.cache_resource(**kwargs)(func)
    except Exception:
        logger.debug(
            "Streamlit cache_resource unavailable; using uncached func", exc_info=True
        )
    return func


# 단어 토큰 정규화용 사전 컴파일 정규식 (hot path에서 매 호출 재컴파일 방지).
# Underscore is stripped too: chunk markdown glues words with markup
# artifacts ("_Direct", "Supervision_<br>") that PDF words never carry.
_RE_WORD_CLEAN = re.compile(r"[^\w]|_")
# Markup glue in chunk text (pymupdf4llm table HTML / emphasis / pipes)
# joins what PDF words keep separate; split on it before tokenizing the
# chunk side so "alpha<br>beta|gamma" aligns with three PDF words.
_RE_MARKUP_GLUE = re.compile(r"<[^>]*>|\*\*|[|]")
_PAGE_INT_RE = re.compile(r"[+-]?\d+(?:\.0+)?")


def _tokens_joining_hyphen_splits(raw_words: Any) -> list[str]:
    """Tokenize chunk words, rejoining line-break hyphen splits.

    PDF words split hyphenated words at line breaks ("ca-" + "pable")
    while chunk text usually keeps them joined ("capable") — a positional
    window then loses alignment after the first split. Merge a token into
    the previous one when the previous raw word ended with "-".
    """
    tokens: list[str] = []
    pending = False
    for word in raw_words:
        token = _RE_WORD_CLEAN.sub("", str(word).lower())
        if not token:
            pending = False
            continue
        if pending and tokens:
            tokens[-1] += token
        else:
            tokens.append(token)
        pending = str(word).rstrip().endswith("-")
    return tokens


def strict_page_int(value: Any, *, allow_nonpositive: bool = False) -> int | None:
    """Strict page-number parse for metadata boundaries (never raises).

    Single source for every page parse in the repo (UI reference/viewer
    coercion, highlight metadata, coord-cache memo boxes): ``int(1.9)``
    truncates and ``int(inf)`` raises OverflowError, so only integral forms
    pass: ints, integral finite floats within a sane bound, and plain
    integer strings (optional all-zero fraction). Scientific, underscore,
    and precision-loss string forms are rejected so rendering/jumping can
    never land on a page nobody cited. The default policy requires
    ``1 <= page <= 10**18`` on every branch — an unbounded raw-int branch
    was how the UI copy drifted (``10**19`` passed as int but not as
    float/str).

    ``allow_nonpositive=True`` is the one sanctioned deviation, for the
    coord-cache memo path only: legacy/0-based stored pages must parse so
    the caller can compare them for equality with the expected page, and
    anything that does not match is dropped there — the value never
    reaches rendering. Parsing stays single-sourced; only the sign policy
    is parameterized.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        if allow_nonpositive:
            return value if abs(value) <= 10**18 else None
        return value if 1 <= value <= 10**18 else None
    if isinstance(value, float):
        if not (math.isfinite(value) and value.is_integer()):
            return None
        if allow_nonpositive:
            return int(value) if abs(value) <= 1e18 else None
        return int(value) if 1 <= value <= 1e18 else None
    if isinstance(value, str):
        text = value.strip()
        if _PAGE_INT_RE.fullmatch(text) is None:
            return None
        digits = text.lstrip("+-").split(".", 1)[0].lstrip("0") or "0"
        if len(digits) > 19:
            return None
        number = int(digits)
        if number > 10**18:
            return None
        if text.startswith("-"):
            number = -number
        if allow_nonpositive:
            return number
        return number if number >= 1 else None
    return None


def finite_coord_value(value: Any) -> float | None:
    """Parse one annotation geometry value strictly, or ``None``.

    Single source for the finite guard shared by the coord-cache memo
    validation and the viewer annotation filter: bools and non-numbers are
    rejected, ints beyond ``10**18`` are rejected before ``float()`` can
    overflow, and non-finite floats (``inf`` serializes to ``null``) are
    dropped. Sign/size policy stays with each caller.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, int) and abs(value) > 10**18:
        return None
    parsed = float(value)
    return parsed if math.isfinite(parsed) else None


def replace_file_with_retry(tmp_path: Path, target_path: Path) -> None:
    """``os.replace`` a temp file onto its target with bounded retry.

    Windows rejects the replace while a reader holds the destination
    (WinError 5), so retry for ~1s (200 x 5ms) before failing loudly with
    the last ``OSError``. The temp file is removed either way; callers keep
    their own cleanup for failures while writing it.
    """
    last_error: OSError | None = None
    try:
        for _ in range(200):
            try:
                os.replace(tmp_path, target_path)
                last_error = None
                break
            except OSError as exc:
                last_error = exc
                time.sleep(0.005)
        if last_error is not None:
            raise last_error
    finally:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            logger.debug("Temp file cleanup failed", exc_info=True)


def _build_line_boxes(
    coords: list, page_val: int, content: str, *, require_span: bool = False
) -> list[dict]:
    """단일 페이지 좌표에서 줄 단위 하이라이트 박스 annotation 목록 생성.

    ``require_span`` 은 다중 페이지 청크에 사용한다. 스팬이 없는 페이지에
    단어 하나의 우연한 일치로 박스가 생기는 것을 막기 위해, 매칭 윈도우가
    최소 절반 이상 일치하지 않으면 폴백 없이 빈 목록을 반환한다.
    """
    # The coord cache is a JSON boundary. Drop truncated entries so one bad
    # tuple cannot abort the whole highlight extraction. Legacy cache rows
    # may be dicts (to_coord5 passes them through); accept those too or the
    # whole page silently loses its highlights.
    normalized: list[tuple[float, float, float, float, str]] = []
    for coord in coords:
        if isinstance(coord, dict):
            raw: tuple[Any, Any, Any, Any, Any] = (
                coord.get("x0"),
                coord.get("y0"),
                coord.get("x1"),
                coord.get("y1"),
                coord.get("word", coord.get("w", coord.get("text", ""))),
            )
        elif isinstance(coord, (list, tuple)) and len(coord) >= 5:
            raw = (coord[0], coord[1], coord[2], coord[3], coord[4])
        else:
            continue
        if any(value is None for value in raw[:4]):
            continue
        with contextlib.suppress(TypeError, ValueError, OverflowError):
            box = (
                float(raw[0]),
                float(raw[1]),
                float(raw[2]),
                float(raw[3]),
                str(raw[4]),
            )
            if all(math.isfinite(value) and value >= 0 for value in box[:4]):
                normalized.append(box)
    coords = normalized

    # [고도화] 연속성 기반 텍스트 매칭 (Sequence Matching)
    # 1. 청크 텍스트와 PDF 텍스트를 순수 단어 토큰으로 정규화
    # Fail-closed 대소문자: 양쪽 모두 lower() 후 비교한다. 기존에는 content만
    # 원문 케이스, pdf만 lower()라 영어 대문자 시작 문장이 절대 매칭되지 않았다.
    # PDF 단어는 공백 기준 토큰이므로 청크도 같은 방식으로 정규화한다.
    # 문장부호 기준 분리(image-text -> image/text)는 PDF 토큰과 수가 어긋나
    # 진짜 시작점의 점수를 깎고 엉뚱한 줄을 최적 위치로 고르게 만든다.
    content_tokens = _tokens_joining_hyphen_splits(
        _RE_MARKUP_GLUE.sub(" ", content).split()
    )
    if not content_tokens:
        return []

    # PDF words arrive pre-split (one coord per word); hyphen-split halves
    # merge into one matching unit while remembering the coord range it
    # spans, so slices below still map back to whole coords.
    pdf_tokens: list[str] = []
    unit_starts: list[int] = []
    unit_ends: list[int] = []
    _pending_hyphen = False
    for _idx, _coord in enumerate(coords):
        _raw_word = str(_coord[4])
        _tok = _RE_WORD_CLEAN.sub("", _raw_word.lower())
        if not _tok:
            if _pending_hyphen and unit_ends:
                unit_ends[-1] = _idx + 1
            _pending_hyphen = False
            continue
        if _pending_hyphen and pdf_tokens:
            pdf_tokens[-1] += _tok
            unit_ends[-1] = _idx + 1
        else:
            pdf_tokens.append(_tok)
            unit_starts.append(_idx)
            unit_ends.append(_idx + 1)
        _pending_hyphen = _raw_word.rstrip().endswith("-")

    # A one/two-token span grounds only when it occurs exactly once on the
    # page. Repeated occurrences (a running header plus the body, a lone
    # stopword) cannot pick a locus; painting the first is wrong-position
    # highlighting, so an ambiguous short span paints nothing.
    short_span_start: int | None = None
    if len(content_tokens) <= 2:
        span_len = len(content_tokens)
        occurrences = [
            j
            for j in range(len(pdf_tokens) - span_len + 1)
            if pdf_tokens[j : j + span_len] == content_tokens
        ]
        if len(occurrences) != 1:
            return []
        short_span_start = occurrences[0]

    # 2. PDF 단어 리스트에서 현재 청크가 시작되는 최적의 지점 검색 (Sliding Window)
    # 세 가지 정렬을 모두 본다. 전체 윈도우가 페이지 안에 들어가는 시작점,
    # 페이지 꼬리에서 잘리는 시작점(청크가 다음 페이지로 이어짐), 그리고
    # 페이지 머리에서 시작하는 이어짐(청크 앞부분이 이전 페이지에 있음).
    # 어느 하나도 조기에 확정하지 않는다 — 80% 근사 일치는 뒤의 완전 일치를
    # 가릴 수 있다.
    n_pdf = len(pdf_tokens)
    n_content = len(content_tokens)
    window_size = min(20, n_content)  # 시작 부분 20단어로 지점 탐색
    best_start = -1
    max_match = 0
    best_run = -1
    best_partial: tuple[int, float, int, int] | None = None
    for j in range(n_pdf):
        compared = min(window_size, n_pdf - j, n_content)
        if compared <= 0:
            continue
        current_match = sum(
            pdf_tokens[j + k] == content_tokens[k] for k in range(compared)
        )
        if compared == window_size and current_match >= max_match:
            # Window ties break by the verbatim prefix run past the window:
            # an early locus matching only the first 20 tokens must not
            # shadow a later locus where the whole span matches verbatim.
            run_limit = min(n_content, n_pdf - j)
            run = 0
            while run < run_limit and pdf_tokens[j + run] == content_tokens[run]:
                run += 1
            if current_match > max_match or run > best_run:
                max_match = current_match
                best_start = j
                best_run = run
        elif compared >= 2:
            proportion = current_match / compared
            threshold = compared if compared <= 5 else math.ceil(0.8 * compared)
            if current_match >= threshold and (
                best_partial is None
                or (current_match, proportion) > (best_partial[0], best_partial[1])
            ):
                best_partial = (current_match, proportion, j, n_pdf)
    # Head continuation may start after a running header, so align at a
    # small page offset as well as at the first page token.
    best_head: tuple[int, float, int, int] | None = None
    for j in range(min(n_pdf, window_size)):
        for k in range(1, n_content):
            compared = min(window_size, n_pdf - j, n_content - k)
            if compared < 2:
                continue
            current_match = sum(
                pdf_tokens[j + t] == content_tokens[k + t] for t in range(compared)
            )
            proportion = current_match / compared
            threshold = compared if compared <= 5 else math.ceil(0.8 * compared)
            if current_match >= threshold and (
                best_head is None
                or (current_match, proportion) > (best_head[0], best_head[1])
            ):
                best_head = (
                    current_match,
                    proportion,
                    j,
                    min(n_pdf, j + (n_content - k)),
                )

    # 3. 매칭된 지점부터 청크 길이만큼의 좌표만 추출
    # 단어 하나의 우연한 일치는 스팬 시작점이 아니다. 본문 윈도우는 꼬리/머리
    # 부분 후보와 같은 80% 기준을 요구한다 — 절반 일치하는 줄은 인용 텍스트를
    # 담고 있지 않으므로 칠하지 않는다. 짧은 윈도우(5단어 이하)는 전부 요구한다.
    match_floor = window_size if window_size <= 5 else math.ceil(0.8 * window_size)
    # Compare candidates by match strength, not by family priority: a weak
    # tail repeat must not shadow a long exact head continuation.
    candidates: list[tuple[int, float, int, int]] = []
    if best_start != -1 and max_match >= match_floor:
        candidates.append(
            (
                max_match,
                max_match / window_size,
                best_start,
                min(n_pdf, best_start + n_content),
            )
        )
    if best_partial is not None:
        candidates.append(best_partial)
    if best_head is not None:
        candidates.append(best_head)

    def _coords_for_units(start: int, end: int) -> list:
        if end <= start or start >= len(pdf_tokens):
            return []
        return coords[unit_starts[start] : unit_ends[min(end, len(pdf_tokens)) - 1]]

    def _unique_bigram_painted_units() -> set[int]:
        # 본문에 연속으로 등장하는 구간만 칠한다. 공유 빅램이 있으면
        # 페이지 전역의 고립 단어를 함께 칠해 엉뚱한 줄을 근거로 보이므로,
        # 빅램 위치 인덱스로 연속 구간을 따라 확장한 토큰만 남긴다.
        bigram_starts: dict[tuple[str, str], list[int]] = {}
        for k in range(len(content_tokens) - 1):
            bigram_starts.setdefault(
                (content_tokens[k], content_tokens[k + 1]), []
            ).append(k)
        runs: list[tuple[int, int, int]] = []
        for j in range(len(pdf_tokens) - 1):
            starts = bigram_starts.get((pdf_tokens[j], pdf_tokens[j + 1]))
            if not starts:
                continue
            for k in starts:
                run = 0
                while (
                    j + run < len(pdf_tokens)
                    and k + run < len(content_tokens)
                    and pdf_tokens[j + run] == content_tokens[k + run]
                ):
                    run += 1
                runs.append((j, k, run))
        # The same run at several loci is ambiguous boilerplate (running
        # header + footer): paint none of its occurrences, mirroring the
        # short-span rule. Unique runs still paint.
        loci_by_run: dict[tuple[int, int], set[int]] = {}
        for j, k, run in runs:
            loci_by_run.setdefault((k, run), set()).add(j)
        painted_units: set[int] = set()
        for j, k, run in runs:
            if len(loci_by_run[(k, run)]) == 1:
                painted_units.update(range(j, j + run))
        return painted_units

    def _coords_for_painted_units(painted_units: set[int]) -> list:
        painted_coords: set[int] = set()
        for unit in painted_units:
            painted_coords.update(range(unit_starts[unit], unit_ends[unit]))
        return [c for idx, c in enumerate(coords) if idx in painted_coords]

    if short_span_start is not None:
        filtered_coords = _coords_for_units(
            short_span_start, short_span_start + len(content_tokens)
        )
    elif candidates:
        _matches, _proportion, slice_start, slice_end = max(
            candidates, key=lambda c: (c[0], c[1])
        )
        filtered_coords = _coords_for_units(slice_start, slice_end)
    elif require_span:
        # Strict pages normally paint nothing without a window candidate.
        # Long spans still fail positionally when chunk/PDF reading orders
        # interleave (table cells, inserted figure text) even though most
        # of the span is present verbatim; accept only high unique-bigram
        # coverage (>=60% of span units). Short spans keep the strict rule.
        painted_units = _unique_bigram_painted_units() if n_content >= 10 else set()
        if painted_units and len(painted_units) * 5 >= n_content * 3:
            filtered_coords = _coords_for_painted_units(painted_units)
        else:
            return []
    else:
        # 매칭 실패 시에만 기존의 루즈한 필터링으로 폴백 (최소 가시성).
        filtered_coords = _coords_for_painted_units(_unique_bigram_painted_units())

    if not filtered_coords:
        return []

    # 4. 줄 단위 그룹화 및 박스 생성
    lines: dict[int, list] = {}
    for c in filtered_coords:
        y_key = round(c[1] / 8) * 8
        if y_key not in lines:
            lines[y_key] = []
        lines[y_key].append(c)

    annotations: list[dict] = []
    for y_key in sorted(lines.keys()):
        line_coords = lines[y_key]
        x_min = min(c[0] for c in line_coords)
        y_min = min(c[1] for c in line_coords)
        x_max = max(c[2] for c in line_coords)
        y_max = max(c[3] for c in line_coords)

        width = x_max - x_min
        height = y_max - y_min
        # Finite inputs can still derive non-finite geometry (overflow);
        # non-finite boxes must never be served to the viewer.
        if (
            x_max > x_min
            and y_max > y_min
            and math.isfinite(width)
            and math.isfinite(height)
        ):
            annotations.append(
                {
                    "page": page_val,
                    "x": x_min,
                    "y": y_min,
                    "width": width,
                    "height": height,
                    "color": "red",
                }
            )

    if annotations:
        logger.debug(
            f"[HIGHLIGHT] Page {page_val}: Found chunk sequence at index {best_start}, created {len(annotations)} line boxes"
        )

    return annotations


def _memo_key_for_doc(
    meta: dict[str, Any], page_val: int, content: str
) -> tuple[str, int, str] | None:
    """어노테이션 메모 키를 구성합니다 (file_hash+page+normtext 해시).

    ``file_hash`` 가 없으면 메모를 사용하지 않고 ``None`` 을 반환합니다.
    """
    file_hash = meta.get("file_hash")
    if not file_hash:
        return None
    try:
        from cache.coord_cache import memo_norm_hash
    except ImportError as e:
        logger.debug(f"[HIGHLIGHT] 메모 해시 로드 실패: {e}")
        return None
    return (str(file_hash), int(page_val), memo_norm_hash(content))


def _memo_lookup(key: tuple[str, int, str]) -> list[dict] | None:
    """메모 적중 시 라인박스를 반환합니다 (fitz 오픈 없음, never raise)."""
    try:
        from cache.coord_cache import coord_cache
    except ImportError as e:
        logger.debug(f"[HIGHLIGHT] 메모 조회 불가: {e}")
        return None
    try:
        return coord_cache.get_annotation_memo_sync(*key)
    except (OSError, ValueError, TypeError, RuntimeError) as e:
        logger.debug(f"[HIGHLIGHT] 메모 조회 실패: {e}")
        return None


def _coord_cache_lookup(file_hash: str, page_num: int) -> list[Any] | None:
    """좌표 캐시 DB(coord_cache)에서 단어 좌표를 동기로 조회합니다."""
    try:
        from cache.coord_cache import coord_cache
    except ImportError as e:
        logger.debug(f"[HIGHLIGHT] 좌표 캐시 로드 불가: {e}")
        return None
    try:
        if hasattr(coord_cache, "get_coords_sync"):
            return coord_cache.get_coords_sync(file_hash, page_num)
        return None
    except (OSError, ValueError, TypeError, RuntimeError) as e:
        logger.debug(f"[HIGHLIGHT] 좌표 캐시 조회 실패: {e}")
        return None


def _rehydrate_page_coords(
    meta: dict[str, Any], file_path: Any
) -> dict[int, list[Any]]:
    """lean 영속화로 제거된 ``page_coords``를 캐시/신선 추출로 복원한다 (다중 페이지만).

    영속화된 메시지 문서는 좌표 블롭이 제거돼 있어(``to_lean_documents``)
    다중 페이지 청크의 보조 페이지를 칠할 수 없다. 하이드레이터 생산자와
    같은 방식으로 페이지별 좌표를 복원하고, 캐시 미스는 신선 추출 후
    캐시에 되돌려 저장한다. 단일 페이지 문서는 기존 경로가 담당하므로 건드리지 않는다.
    """
    pages_raw = meta.get("pages")
    if not pages_raw:
        return {}
    pages = [
        page_num
        for raw_page in pages_raw
        if (page_num := strict_page_int(raw_page)) is not None
    ]
    if len(pages) <= 1:
        return {}
    file_hash = meta.get("file_hash")
    if not file_hash:
        return {}

    page_coords: dict[int, list[Any]] = {}
    miss_pages: list[int] = []
    for page_num in pages:
        cached = _coord_cache_lookup(str(file_hash), page_num)
        if cached:
            page_coords[page_num] = cached
        else:
            miss_pages.append(page_num)
    if not miss_pages or not file_path or not os.path.exists(str(file_path)):
        return page_coords

    try:
        from core.document_hydrator import _extract_pages_words_sync
    except ImportError as e:
        logger.debug(f"[HIGHLIGHT] 신선 좌표 추출 불가: {e}")
        return page_coords
    cache: Any = None
    generation: tuple[int, int] | None = None
    try:
        from cache.coord_cache import coord_cache as cache

        # Snapshot before extraction: a clear_cache landing during the
        # extraction must not be undone by these late saves.
        generation = cache._write_generation_snapshot(str(file_hash))
    except ImportError as e:
        logger.debug(f"[HIGHLIGHT] 좌표 캐시 저장 불가: {e}")
    extracted = _extract_pages_words_sync(
        str(file_path), [(p, None) for p in miss_pages]
    )
    for page_num, coords in zip(miss_pages, extracted, strict=True):
        if not coords:
            continue
        page_coords[page_num] = coords
        if cache is not None:
            try:
                cache.save_coords_sync(
                    str(file_hash), page_num, coords, generation=generation
                )
            except (OSError, ValueError, TypeError, RuntimeError) as e:
                logger.debug(f"[HIGHLIGHT] 좌표 캐시 저장 실패: {e}")
    return page_coords


def _memo_store(key: tuple[str, int, str], doc_annots: list[dict]) -> None:
    """확정 라인박스를 메모에 저장합니다 (실패해도 추출 결과에 영향 없음)."""
    try:
        from cache.coord_cache import coord_cache
    except ImportError as e:
        logger.debug(f"[HIGHLIGHT] 메모 저장 불가: {e}")
        return
    try:
        generation = coord_cache._write_generation_snapshot(key[0])
        coord_cache.save_annotation_memo_sync(*key, doc_annots, generation=generation)
    except (OSError, ValueError, TypeError, RuntimeError) as e:
        logger.debug(f"[HIGHLIGHT] 메모 저장 실패: {e}")


def _ranked_doc_indices(
    documents: list, citations: list[dict[str, Any]] | None
) -> list[int]:
    """인용 순위대로 문서 인덱스를 정렬합니다 (Task 4 lazy prewarm).

    ``citations`` 가 없으면 입력 순서(검색 랭크) 그대로 반환합니다.
    있으면 ``doc_id``/``page`` 가 인용된 문서만 인용 등장 순서대로 반환하고,
    인용되지 않은 페이지는 제외합니다 (뷰어는 한 페이지만 보여주므로
    표시되지 않을 페이지는 eager 계산하지 않습니다). 인용과 매칭되는
    문서가 하나도 없으면(stale 인용) 전체를 입력 순서대로 반환합니다.
    """
    total = list(range(len(documents)))
    if not citations:
        return total
    doc_rank: dict[str, int] = {}
    page_rank: dict[int, int] = {}
    for order, cit in enumerate(citations):
        if not isinstance(cit, dict):
            continue
        sid = cit.get("doc_id")
        if sid is not None:
            key = str(sid)
            if key not in doc_rank:
                doc_rank[key] = order
        cited_page = strict_page_int(cit.get("page"))
        if cited_page is not None and cited_page not in page_rank:
            page_rank[cited_page] = order
    if not doc_rank and not page_rank:
        return total
    scored: list[tuple[int, int]] = []
    for idx, doc in enumerate(documents):
        try:
            stable_id = doc_stable_id(doc)
        except (TypeError, ValueError, AttributeError):
            stable_id = ""
        if isinstance(doc, dict):
            meta = doc.get("metadata", {}) or {}
        else:
            meta = getattr(doc, "metadata", None) or {}
        parsed_page = strict_page_int(meta.get("page", 1))
        doc_page = parsed_page if parsed_page is not None else 1
        # Page rank is only a fallback for citations that carry no doc_id
        # at all. Enriched citations always carry both, and OR-ing the page
        # rank would pull every sibling chunk on the cited page into the
        # highlight set.
        best = min(
            doc_rank.get(stable_id, 10**9),
            doc_rank.get(str(meta.get("doc_id", "")), 10**9)
            if meta.get("doc_id") is not None
            else 10**9,
            10**9 if doc_rank else page_rank.get(doc_page, 10**9),
        )
        if best >= 10**9:
            continue
        scored.append((best, idx))
    if not scored:
        return total
    scored.sort(key=lambda item: (item[0], item[1]))
    return [idx for _, idx in scored]


def _extract_search_sentences(content: str, min_len: int = 20) -> list[str]:
    """하이라이트 검색 쿼리 문장을 추출합니다 (5 regex 패스 유지, 최대 3문장).

    호출자는 이미 소문자화된 본문을 넘기며, fitz 핸들 바깥에서 호출해도
    되지만 Task 4 그룹화 경로에서는 단일 오픈 블록 안에서 페이지별로
    호출됩니다 (오픈은 파일당 1회, 문장당 검색만 반복).
    """
    # 1. HTML 태그 제거 (예: <img src="...">)
    text = re.sub(r"<[^>]+>", " ", content)

    # 2. 마크다운 및 특수문자 제거 (기존보다 강화, 따옴표 포함)
    text = re.sub(r"[#*`_~\[\]()\"']", "", text)

    # 3. 연속 공백 제거 및 앞뒤 공백 제거
    text = re.sub(r"\s+", " ", text).strip()

    # 4. 소문자 변환
    clean_content = text.lower()

    # 5. 문장 분리 (줄바꿈 포함)
    raw_sentences = re.split(r"[.!?\n]", clean_content)

    sentences: list[str] = []
    for s in raw_sentences:
        s = s.strip()

        # Minimum length was raised from 8 to 20. Callers pass a lower value
        # for an explicit grounded span.
        if len(s) < min_len:
            continue

        # [필터링 2] 숫자나 특수문자로만 구성된 쓰레기 데이터 제거
        if re.match(r"^[\d\s\W]+$", s):
            continue

        # [필터링 3] 표/그림 캡션 등 불필요한 메타데이터 제거 (휴리스틱)
        # 예: "table 1", "figure 3", "page 10" 등으로 시작하는 경우
        if re.match(r"^(table|figure|fig\.|tab\.)\s*\d+", s):
            continue

        # [필터링 4] 참고문헌 패턴 (예: [1], (2020)) 등으로 시작하는 경우
        if re.match(r"^[\(\[]\s*\d+\s*[\)\]]", s):
            continue

        sentences.append(s)

    return sentences[:3]


def extract_annotations_from_docs(
    documents: list, citations: list[dict[str, Any]] | None = None
) -> list[dict]:
    """
    검색된 문서들의 메타데이터에서 좌표 정보를 추출하여
    현재 청크의 텍스트와 일치하는 영역만 줄(Line) 단위로 하이라이트합니다.

    Task 4 lazy citation-rank prewarm: 같은 PDF의 여러 청크는 파일당 1회만
    열고(``open_pdf_document`` 호이스트), ``citations`` 가 주어지면 인용된
    페이지부터 인용 순서대로 계산합니다. 표시되지 않을 페이지는 eager
    계산하지 않으며, 나머지는 참조 클릭 시점에 lazy 계산됩니다. 메모 적중은
    fitz 오픈 없이 O(1) 반환됩니다 (Wave2 계약 유지).
    """
    annotations: list[dict] = []
    if not documents:
        return annotations

    logger.info(f"[HIGHLIGHT] Processing {len(documents)} docs for annotations")

    ranked_indices = _ranked_doc_indices(documents, citations)
    pending: list[dict[str, Any]] = []

    for _i in ranked_indices:
        doc = documents[_i]
        if (
            not isinstance(doc, dict)
            and not hasattr(doc, "metadata")
            and not hasattr(doc, "page_content")
        ):
            # None/scalar documents degrade to no-highlight for that entry
            # instead of crashing the whole extraction.
            continue
        raw_meta = (
            getattr(doc, "metadata", {})
            if hasattr(doc, "metadata")
            else doc.get("metadata", {})
        )
        meta = raw_meta if isinstance(raw_meta, dict) else {}
        raw_content = (
            getattr(doc, "page_content", "")
            if hasattr(doc, "page_content")
            else doc.get("page_content", "")
        )
        # Malformed document text (None/int from a corrupt cache row) must
        # degrade to no-highlight, never crash the whole extraction.
        content = raw_content.lower() if isinstance(raw_content, str) else ""
        # The reference row shows citation.text_span as its excerpt. Highlight
        # that same span when the prewarm snapshot carries it; falling back to
        # the whole chunk paints unrelated leading sentences.
        grounded = meta.get("grounded_span")
        grounded_text = (
            grounded.strip().lower()
            if isinstance(grounded, str) and grounded.strip()
            else ""
        )
        search_content = grounded_text or content
        file_path = meta.get("file_path") or meta.get("source")

        # coord_cache_error: 좌표 캐시 읽기 실패로 좌표를 전혀 얻을 수 없음.
        # 일반 '좌표 없음'과 구분하기 위해 on-demand fitz 추출(일반 경로)을
        # 건너뛰어 이 문서는 빈 하이라이트로 남긴다. (실패를 명시적으로 표시)
        if meta.get("coord_cache_error"):
            logger.info(f"[HIGHLIGHT] coord_cache_error: 하이라이트 생략 ({file_path})")
            continue

        # 다중 페이지 청크: 페이지별 좌표(page_coords)로 줄 단위 하이라이트 생성
        page_coords = meta.get("page_coords")  # dict[int, list] | None
        if not page_coords:
            page_coords = _rehydrate_page_coords(meta, file_path) or None
        if page_coords:
            strict_pages = [
                (page_num, coords)
                for raw_page, coords in page_coords.items()
                if coords and (page_num := strict_page_int(raw_page)) is not None
            ]
            for page_val, coords in sorted(strict_pages, key=lambda kv: kv[0]):
                annotations.extend(
                    _build_line_boxes(
                        coords, page_val, search_content, require_span=True
                    )
                )
            continue

        # 기존 단일 페이지 경로 (word_coords 또는 on-demand fitz)
        page_val = strict_page_int(meta.get("page", 1)) or 1
        all_coords = meta.get("word_coords", [])
        if all_coords:
            annotations.extend(_build_line_boxes(all_coords, page_val, search_content))
            continue

        # [고도화] On-demand 좌표 추출 (Strategy C)
        # 메타데이터에 좌표가 없으면 PDF 파일에서 실시간으로 검색합니다.
        # [Wave2] 메모 우선: 적중이면 fitz 오픈 없이 O(1) 반환합니다.
        if not file_path or not os.path.exists(file_path):
            logger.debug(
                f"[HIGHLIGHT] Conditions not met: coords={len(all_coords)}, path_exists={os.path.exists(file_path) if file_path else 'N/A'}"
            )
            continue
        memo_key: tuple[str, int, str] | None = _memo_key_for_doc(
            meta, page_val, search_content
        )
        if memo_key is not None:
            memo_hit = _memo_lookup(memo_key)
            if memo_hit is not None:
                annotations.extend(memo_hit)
                continue

        # [Task 3] 좌표 캐시(coord_cache) 우선 확인: hydrate_documents가 백그라운드에서
        # 좌표를 복구/저장 중일 수 있으므로 짧은 폴링으로 동기화하여 온디맨드 fitz 검색을 건너뛴다.
        file_hash = meta.get("file_hash")
        if file_hash:
            cached_coords = None
            for _attempt in range(3):
                cached_coords = _coord_cache_lookup(str(file_hash), page_val)
                if cached_coords is not None:
                    break
                if _attempt < 2:
                    time.sleep(0.02)
            if cached_coords is not None:
                cache_annots = _build_line_boxes(
                    cached_coords, page_val, search_content
                )
                if cache_annots:
                    annotations.extend(cache_annots)
                    if memo_key is not None:
                        _memo_store(memo_key, cache_annots)
                    continue

        pending.append(
            {
                "content": search_content,
                "full_content": content,
                "file_path": str(file_path),
                "page_val": page_val,
                "memo_key": memo_key,
                "grounded": bool(grounded_text),
                "min_len": 1 if grounded_text else 20,
                "min_query_len": 1 if grounded_text else 12,
            }
        )

    # Task 4: 파일당 단일 오픈 — 같은 PDF의 대기 청크를 한 핸들 안에서
    # 인용 순위대로 처리합니다 (5 regex 패스는 페이지별 문장 추출에 유지).
    grouped: dict[str, list[dict[str, Any]]] = {}
    for item in pending:
        grouped.setdefault(item["file_path"], []).append(item)
    for file_path, items in grouped.items():
        try:
            with open_pdf_document(file_path) as pdf:
                # page와 textpage를 함께 보관하여 C-Level 약참조가 해제되지 않도록 강한 참조 유지
                page_cache: dict[int, tuple[Any, Any]] = {}
                for item in items:
                    page_val = int(item["page_val"])
                    content = str(item["content"])
                    full_content = str(item["full_content"])
                    memo_key = item["memo_key"]
                    min_len = int(item["min_len"])
                    min_query_len = int(item["min_query_len"])
                    try:
                        if page_val not in page_cache:
                            p = pdf[page_val - 1]
                            page_cache[page_val] = (p, p.get_textpage())
                        page, textpage = page_cache[page_val]
                        if item.get("grounded"):
                            # An explicit cited span is searched as-is: the
                            # whole-chunk sentence filters (table captions,
                            # references) must not drop it and fall back to
                            # painting unrelated chunk sentences.
                            # Markup glue ("<br>", "**", "|") inside the
                            # span can never match PDF text as-is; split it
                            # into plain words before searching.
                            fragments = [
                                " ".join(_RE_MARKUP_GLUE.sub(" ", s).split())
                                for s in re.split(r"[.!?\n]", content)
                                if s.strip()
                            ]
                            # Splitting "U.S. ..." yields 1-letter fragments
                            # whose search paints unrelated lines; when the
                            # split produced several pieces, drop the tiny
                            # abbreviation/decimal artifacts.
                            sentences = (
                                [s for s in fragments if len(s) >= 8]
                                if len(fragments) > 1
                                else fragments
                            )
                        else:
                            sentences = _extract_search_sentences(
                                content, min_len=min_len
                            ) or _extract_search_sentences(full_content)

                        doc_quads = []
                        # [최적화] TextPage를 사용하여 고속 검색 (상한: 3문장 x 선두 1프로브)
                        for search_query in sentences:
                            if not search_query:
                                continue

                            # [후속] 페이지별 탐색 쿼리 로그 폭사 차단 (문서당 수십 줄).
                            # 하이라이트 정상 동작과 무관한 진단 로그이므로 DEBUG로 강등.
                            logger.debug(
                                f"[HIGHLIGHT] Searching query on page {page_val}: '{search_query}'"
                            )

                            part = search_query[:40].strip()
                            if len(part) < min_query_len:
                                continue
                            quads = page.search_for(part, textpage=textpage)
                            # A grounded cited sentence must paint in full:
                            # the 40-char prefix probe alone truncates a
                            # one-line sentence past the probe window, so
                            # re-search with the whole fragment first.
                            if item.get("grounded") and len(search_query) > len(part):
                                full_quads = page.search_for(
                                    search_query[:400].strip(),
                                    textpage=textpage,
                                )
                                if full_quads:
                                    quads = full_quads
                            # A shared long prefix paints every matching
                            # line; re-search with more of the sentence and
                            # keep only the disambiguated hits.
                            if (
                                len(quads) > 1
                                and len(search_query) > len(part)
                                and len({round(q.y0 / 5) for q in quads}) > 1
                            ):
                                full_quads = page.search_for(
                                    search_query[:200].strip(),
                                    textpage=textpage,
                                )
                                if full_quads:
                                    quads = full_quads
                            # A grounded one/two-token fragment found on
                            # several lines (a lone stopword) cannot pick a
                            # locus; painting every line is wrong-position
                            # highlighting. Unique short phrases still paint.
                            if (
                                quads
                                and item.get("grounded")
                                and len(search_query.split()) <= 2
                                and len({round(q.y0 / 5) for q in quads}) > 1
                            ):
                                continue
                            if quads:
                                doc_quads.extend(quads)

                        doc_annots: list[dict] = []
                        if doc_quads:
                            # [핵심 개선] 줄 단위 병합 로직 (Line Merging)
                            on_demand_lines: dict[float, list] = {}
                            for q in doc_quads:
                                y_key = round(q.y0 / 5) * 5
                                if y_key not in on_demand_lines:
                                    on_demand_lines[y_key] = []
                                on_demand_lines[y_key].append(q)

                            for y_key in sorted(on_demand_lines.keys()):
                                group = on_demand_lines[y_key]
                                x_min = min(r.x0 for r in group)
                                y_min = min(r.y0 for r in group)
                                x_max = max(r.x1 for r in group)
                                y_max = max(r.y1 for r in group)

                                quad_width = x_max - x_min
                                quad_height = y_max - y_min
                                if (
                                    x_max > x_min
                                    and y_max > y_min
                                    and math.isfinite(quad_width)
                                    and math.isfinite(quad_height)
                                ):
                                    doc_annots.append(
                                        {
                                            "page": page_val,
                                            "x": x_min,
                                            "y": y_min,
                                            "width": quad_width,
                                            "height": quad_height,
                                            "color": "red",
                                        }
                                    )
                        annotations.extend(doc_annots)
                        if memo_key is not None:
                            _memo_store(memo_key, doc_annots)
                    except Exception as e:
                        logger.error(f"[HIGHLIGHT] On-demand search failed: {e}")
                        continue
        except Exception as e:
            logger.error(f"[HIGHLIGHT] On-demand search failed: {e}")
            continue

    if annotations:
        pages = sorted({a["page"] for a in annotations})
        logger.info(
            f"[HIGHLIGHT] PDF 하이라이트 생성 완료: {len(annotations)}개 영역 (대상 페이지: {pages})"
        )

    return annotations


__all__ = [
    "compute_file_hash",
    "count_tokens_rough",
    "doc_stable_id",
    "extract_annotations_from_docs",
    "fast_hash",
    "normalize_latex_delimiters",
    "preprocess_text",
    "run_in_background_worker",
    "safe_cache_data",
    "safe_cache_resource",
    "strip_context_tokens",
    "_build_line_boxes",
]
