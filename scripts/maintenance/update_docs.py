"""Unified drift-sync for the repository's key documentation.

One entry point keeps every machine-derivable documentation section in sync
with its source:

- readme.md          delegated to update_readme.py (single owner of the
                     TECH_STACK / TEST_COUNTS / SETTINGS / BADGES blocks)
- scripts/README.md  script inventory tables generated from the files that
                     actually live under scripts/; an undocumented script
                     fails the sync instead of silently drifting
- docs/README.md     documentation index generated from the docs/ tree; an
                     unlisted or vanished doc file fails the sync

Run (from repo root):
    python scripts/maintenance/update_docs.py --write   # converge (default)
    python scripts/maintenance/update_docs.py --check   # report drift, never write

Exit codes: 0 = synced/clean, 1 = drift found (check mode), 2 = structural
error (missing marker, undocumented script, stale description, ...). The
nightly docs-drift gate in ci_parity.py runs --check; run --write after
adding, renaming, or deleting scripts or docs.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

# Sibling maintenance tool and single owner of the readme marker blocks; the
# marker/replace/atomic-write helpers below are reused from it so the regex
# machinery cannot drift between the two tools.
import update_readme

ROOT_DIR = _HERE.parent.parent

# One error class for the whole tool: the reused update_readme helpers raise
# update_readme.SyncError, so aliasing keeps every failure catchable once.
SyncError = update_readme.SyncError


class DocSection(NamedTuple):
    name: str
    marker: str
    producer: Callable[[Path], str]
    sources: tuple[str, ...]


@dataclass(frozen=True)
class MarkedDoc:
    relpath: str
    sections: tuple[DocSection, ...]


@dataclass(frozen=True)
class DocsIndexEntry:
    category: str | None  # None = top-level bullet
    path: str  # docs-relative file, directory ("superpowers/"), or "../" link
    label: str
    description: str


# ---------------------------------------------------------------------------
# scripts/README.md: script inventory tables
# ---------------------------------------------------------------------------
# Every top-level scripts/<folder>/*.py (and scripts/*.py for the root tools)
# must have a purpose here. Undocumented scripts and descriptions for deleted
# scripts both fail the sync, so the tables cannot drift from the tree.

SCRIPT_DESCRIPTIONS: dict[str, str] = {
    # --- scripts/benchmarks/ ---
    "scripts/benchmarks/bench_doc_analysis.py": (
        "문서 분석(인제스트) 단계별 소요 시간과 토큰 카운트 작업량 측정 — "
        "단계별 wall time과 청킹 경로의 token-counting 작업을 reports/ JSON으로 기록"
    ),
    "scripts/benchmarks/bench_ingest_bottleneck.py": (
        "콜드 문서 인제스트 측정(빌드 경로의 tokenizer 로드 포함) — 매 호출을 새 "
        "프로세스로 실행해 [INDEX][TIMING] 로그의 단계별 시간 + wall time 보고"
    ),
    "scripts/benchmarks/bench_query_latency.py": (
        "쿼리 지연 시간 벤치마크 — 쿼리별 대기 시간/TTFT 분포"
    ),
    "scripts/benchmarks/bench_rerank_variants.py": (
        "실제 검색 후보 풀에서 FlashRank 리랭크 변형 비교 — 프로덕션 충실도 "
        "검색(k=18, dynamic top-k) 후 max_length/ONNX threads 변형의 지연·품질 비교"
    ),
    "scripts/benchmarks/bench_stream_citations.py": (
        "스트리밍 인용 경로 마이크로벤치 — citations_add 이벤트별/최종 배치의 "
        "병합·하이드레이션 시간 측정 (LLM/Streamlit 서버/PDF 불필요)"
    ),
    "scripts/benchmarks/bench_stream_scroll.py": (
        "실제 Streamlit 토큰 스트림 중 DOM 조회 측정 — 프로덕션 스크롤러 JS가 "
        "60 chunks 스트림 동안 만든 querySelector 호출 수 보고"
    ),
    "scripts/benchmarks/benchmark_aggregator.py": "벤치마크 결과 취합 — 보고서 집계 자료",
    "scripts/benchmarks/benchmark_reranker.py": (
        "리랭커 성능 프로파일링 — 리랭킹 지연 시간 및 메모리"
    ),
    "scripts/benchmarks/compare_chunking_methods.py": (
        "Recursive vs 현재 설정(시맨틱/chonkie) 청킹 비교 — 청크 수·길이·토큰 p95 비교표"
    ),
    "scripts/benchmarks/compare_qwen_models.py": (
        "Qwen 모델 간 지연/품질 비교 — 모델별 벤치마크 비교표"
    ),
    "scripts/benchmarks/embedding_perf.py": (
        "임베딩 모델별 생성 속도 비교 — 초당 임베딩 생성 수 (Tokens/sec)"
    ),
    "scripts/benchmarks/parser_perf.py": (
        "PDF 마크다운 추출 엔진 속도 측정 — 페이지당 텍스트 추출 소요 시간"
    ),
    "scripts/benchmarks/quality_eval.py": (
        "리랭커/품질 평가 벤치마크 — 리랭킹 지연 시간 및 품질 지표"
    ),
    "scripts/benchmarks/total_load_perf.py": (
        "문서 로드/인덱싱 시간 측정 — 로드 소요 시간 및 메모리 점유율"
    ),
    "scripts/benchmarks/total_rag_perf.py": (
        "전체 RAG 파이프라인 E2E 시간 측정 — 첫 토큰 생성 시간(TTFT) 및 전체 응답 시간"
    ),
    # --- scripts/evaluation/ ---
    "scripts/evaluation/check_f1_report.py": (
        "F1 라우팅 가중치 리포트 CI 자가 점검 — repro_h3_weights 리포트의 "
        "가중치 셀(BM25,FAISS)과 Misrouted 분보를 코드 열거 세트와 대조"
    ),
    "scripts/evaluation/compare_configs.py": "설정별(가중치 등) 품질 비교 실험",
    "scripts/evaluation/eval_advanced_retrieval.py": "검색/리랭킹 상세 지표 산출",
    "scripts/evaluation/eval_grader.py": "답변 채점 도구",
    "scripts/evaluation/eval_highlight_precision.py": "하이라이트 정밀도 평가",
    "scripts/evaluation/eval_qa_trace.py": (
        "실사용 Q&A 트레이스(.jsonl) 오프라인 평가 — logs/qa_trace.jsonl을 "
        "테스트셋과 조인, 선택적 judge 점수 후 reports/ JSON+Markdown 리포트"
    ),
    "scripts/evaluation/eval_quality.py": "종합 품질 평가 하네스",
    "scripts/evaluation/eval_retrieval.py": "검색 성능 지표 산출",
    "scripts/evaluation/evaluate_diverse_questions.py": "다양한 질의 유형 평가",
    "scripts/evaluation/gen_testset.py": "PDF에서 Q&A 테스트셋 생성",
    "scripts/evaluation/quick_eval.py": (
        "**[핵심]** 데일리 고속 품질 평가 — LLM 채점(1-5점)과 의미론적 유사도를 "
        "동시 측정해 개발 과정에서 가장 빠르게 품질 확인"
    ),
    "scripts/evaluation/repro_h1_json.py": (
        "H1 Strict-JSON 실패 외부 재현 — config.yml v2.0 템플릿 로드 + 적대적 "
        "컨텍스트 7종 구성, Ollama 호출 불필요"
    ),
    "scripts/evaluation/repro_h3_weights.py": (
        "H3 앙상블 동적 가중치 라우팅 외부 재현 — 실제 config.yml 라우팅 파라미터로 "
        "12개 질문(키워드형 6/의미형 6) 분류 + 가중치 히트맵"
    ),
    "scripts/evaluation/repro_reference_citations.py": (
        "짧은 키워드 쿼리의 참고문헌 섹션 인용 재현 — CM3 논문을 앱과 동일하게 "
        "빌드 후 쿼리별 검색 청크(page/section)와 최종 인용 페이로드 출력"
    ),
    "scripts/evaluation/simple_eval.py": "간편 품질 점검",
    "scripts/evaluation/test_breakpoint_06.py": (
        "H1 재현: 시맨틱 브레이크포인트 0.6의 과도한 파편화 검증 — "
        "similarity_threshold가 cosine distance로 오용되는 경로 분석"
    ),
    # --- scripts/maintenance/ ---
    "scripts/maintenance/capture_readme_shots.py": (
        "실행 중인 Streamlit 앱에서 README 스크린샷 캡처 — headless 서버 기동, "
        "픽스처 PDF 업로드, 이미지 + 캡처 매니페스트 기록 (Ollama/Playwright 필요)"
    ),
    "scripts/maintenance/check_imports.py": (
        "scripts/tests first-party import 스윕 백스톱"
    ),
    "scripts/maintenance/check_push_refs.py": (
        "체크아웃된 HEAD를 대상이 아닌 refspec의 푸시 거부 — pre-push stdin "
        "리드(ref) 검증, 게이트되지 않은 트리의 푸시 차단"
    ),
    "scripts/maintenance/check_tracked_files.py": (
        "git 추적되는 툴/에이전트 상태·시크릿·스크래치 덤프 차단 — denylist 기반 "
        "hygiene 게이트 (pre-push + 항상-on hygiene.yml)"
    ),
    "scripts/maintenance/ci_parity.py": (
        "로컬 pre-push 훅과 GitHub Actions의 공유 게이트 러너 — "
        "static/security/tests/hygiene/nightly/extended/real 그룹 실행"
    ),
    "scripts/maintenance/clean_artifacts.py": "로그/임시/캐시 정리",
    "scripts/maintenance/export_openapi.py": (
        "API OpenAPI 스키마 내보내기 — docs/api/openapi.json (UTF-8, LF 직접 기록)"
    ),
    "scripts/maintenance/migrate_cache_v1_to_v2.py": (
        "이전 캐시 형식을 최신 버전으로 변환"
    ),
    "scripts/maintenance/run_ci_checks.py": (
        "Deprecated alias for the `--only tests` group in `ci_parity.py`; "
        "gate commands live in `ci_parity.py`"
    ),
    "scripts/maintenance/update_docs.py": (
        "주요 문서 일괄 갱신/드리프트 점검 — readme.md, scripts/README.md, "
        "docs/README.md (야간 docs-drift 게이트가 --check 실행)"
    ),
    "scripts/maintenance/update_readme.py": (
        "README 자동 갱신 도구 — update_docs.py가 위임 호출하는 readme 블록 오너"
    ),
    "scripts/maintenance/verify_ci_logic.py": "CI 로직 사양 검증",
    "scripts/maintenance/verify_integrity.py": (
        "시스템 구성 요소 및 모델 파일 무결성 점검"
    ),
    "scripts/maintenance/verify_requirements.py": ("requirements.txt 버전/상태 검증"),
    # --- scripts/verification/ ---
    "scripts/verification/compare_build_completion.py": (
        "기록된 빌드 트레이스를 완료 인디케이터 변형으로 리플레이 — "
        "BuildState/to_viewmodel 지표 출력, JSON은 DOM 체크의 입력"
    ),
    "scripts/verification/formal_verify_autoscroll_latch.py": (
        "채팅 자동 스크롤 래치의 유한 상태 형식 검증 — 이벤트 인터리빙 나열로 "
        "스트리밍 팔로업/스크롤 업 보존 속성 증명"
    ),
    "scripts/verification/measure_ui_layout.py": (
        "여러 뷰포트에서 렌더링된 메인 UI 레이아웃 측정 — 뷰포트별 JSON+PNG, "
        "실제 브라우저 프레임과 비교"
    ),
    "scripts/verification/probe_qwen3_thinking.py": (
        "Qwen3 모델 사고(reasoning) 동작 검증"
    ),
    "scripts/verification/record_build_event_trace.py": (
        "fake embedder로 실제 BuildEvent 스트림 기록 — reports/ 트레이스는 "
        "완료 인디케이터 비교 하네스의 입력"
    ),
    "scripts/verification/verify_full_pipeline.py": (
        "실PDF+Ollama 풀 파이프라인 E2E (빌드 단계·aquery·스트리밍 인용). "
        "`--mode smoke`로 단축"
    ),
    # --- scripts/ (root tools) ---
    "scripts/gate_tail.py": (
        "테일 + 위생 + 성능 게이트 스위트(Waves 1-3 집계) — 체크별 PASS/FAIL과 "
        "수치를 reports/tail_gate_*.md로 기록"
    ),
    "scripts/kill_streamlit.py": "실행 중인 Streamlit 프로세스 종료",
    "scripts/layout_probe.py": "Streamlit 레이아웃 진단 운영 도구",
    "scripts/measure_stream_to_citation_gap.py": (
        "스트리밍 완료 → 인용 페인팅 간격 측정 — 기존 하네스가 놓치는 "
        "포스트 스트림 finalize 간격(join-block → live persist → finalize → "
        "pdf finalize)의 사각지대를 측정"
    ),
    "scripts/measure_tail.py": (
        "테일 지연 베이스라인 하네스 (읽기 전용) — seeded synthetic 턴 3회의 "
        "tail span 측정 후 reports/ JSON 기록"
    ),
    "scripts/verify_citation_tail.py": (
        "인용 테일 검증 — 실제 PartialCitationScanner + merge_citations_add에 "
        "구조화 JSON 토큰 스트림 재생, mid-stream 첫 증분 인용 도착/병합 일치 확인"
    ),
    "scripts/verify_e2e_all.py": (
        "Streamlit E2E 통합 검증 (DOM/스크롤/입력) — "
        "`verify_dom_structure`·`verify_ui_scrolling`·`test_chat_scroll`를 대체"
    ),
    "scripts/visual_qa_automation.py": "시각적 QA 자동화",
}

# (marker, subfolder under scripts/; "" = scripts root tools)
SCRIPT_TABLE_SECTIONS: tuple[tuple[str, str], ...] = (
    ("SCRIPTS_BENCHMARKS", "benchmarks"),
    ("SCRIPTS_EVALUATION", "evaluation"),
    ("SCRIPTS_MAINTENANCE", "maintenance"),
    ("SCRIPTS_VERIFICATION", "verification"),
    ("SCRIPTS_ROOT_TOOLS", ""),
)

_SCRIPT_SECTION_NAMES: dict[str, str] = {
    "SCRIPTS_BENCHMARKS": "Script Benchmarks",
    "SCRIPTS_EVALUATION": "Script Evaluation",
    "SCRIPTS_MAINTENANCE": "Script Maintenance",
    "SCRIPTS_VERIFICATION": "Script Verification",
    "SCRIPTS_ROOT_TOOLS": "Root Scripts",
}


def _folder_prefix(subdir: str) -> str:
    return f"scripts/{subdir}" if subdir else "scripts"


def _scripts_table_producer(marker: str, subdir: str) -> Callable[[Path], str]:
    def produce(root: Path) -> str:
        folder = root / _folder_prefix(subdir)
        if not folder.is_dir():
            raise SyncError(f"{marker}: missing script folder: {folder}")
        prefix = _folder_prefix(subdir)
        files = sorted(
            path for path in folder.glob("*.py") if path.name != "__init__.py"
        )
        rows = ["| 도구명 | 용도 |", "| :--- | :--- |"]
        for path in files:
            key = path.relative_to(root).as_posix()
            purpose = SCRIPT_DESCRIPTIONS.get(key)
            if purpose is None:
                raise SyncError(
                    f"{marker}: undocumented script {key} — add its purpose to "
                    "SCRIPT_DESCRIPTIONS in update_docs.py"
                )
            rows.append(f"| **`{path.name}`** | {purpose} |")
        stale = sorted(
            key
            for key in SCRIPT_DESCRIPTIONS
            if Path(key).parent.as_posix() == prefix and not (root / key).is_file()
        )
        if stale:
            raise SyncError(
                f"{marker}: description(s) for missing script(s): "
                f"{', '.join(stale)} — remove them from SCRIPT_DESCRIPTIONS"
            )
        return "\n".join(rows)

    return produce


SCRIPTS_README_DOC = MarkedDoc(
    relpath="scripts/README.md",
    sections=tuple(
        DocSection(
            _SCRIPT_SECTION_NAMES[marker],
            marker,
            _scripts_table_producer(marker, subdir),
            (_folder_prefix(subdir),),
        )
        for marker, subdir in SCRIPT_TABLE_SECTIONS
    ),
)


# ---------------------------------------------------------------------------
# docs/README.md: documentation index
# ---------------------------------------------------------------------------
# Curated index entries. Every docs/**/*.{md,json} file (minus the excluded
# bulk-history dirs and docs/README.md itself) must be listed, and every
# listed file must exist, so the index cannot drift from the tree.

DOCS_INDEX: tuple[DocsIndexEntry, ...] = (
    DocsIndexEntry(
        "architecture",
        "architecture/SYSTEM_OVERVIEW.md",
        "System Overview",
        "High-level architecture, data flow, and key pillars.",
    ),
    DocsIndexEntry(
        "architecture",
        "architecture/STREAMING_INTEGRITY_PROTOCOL.md",
        "Streaming Integrity Protocol",
        "Protocol for zero-duplicate, high-performance streaming.",
    ),
    DocsIndexEntry(
        "ops",
        "ops/SECURITY_IMPLEMENTATION.md",
        "Security Implementation",
        "Cache integrity and security layers.",
    ),
    DocsIndexEntry(
        "ops",
        "ops/TROUBLESHOOTING.md",
        "Troubleshooting",
        "Common issues and solutions.",
    ),
    DocsIndexEntry(
        None,
        "tasks/TESTING_STRATEGY.md",
        "Testing Strategy",
        "Test hierarchy, execution guide, and benchmarks.",
    ),
    DocsIndexEntry(
        "api",
        "api/openapi.json",
        "OpenAPI JSON",
        "Raw API schema.",
    ),
    DocsIndexEntry(
        "api",
        "citation_schema_snapshot.json",
        "Citation Schema Snapshot",
        "Frozen citation JSON schema.",
    ),
    DocsIndexEntry(
        "redteam",
        "redteam/audit_log.md",
        "Audit Log",
        "Dated adversarial audit history.",
    ),
    DocsIndexEntry(
        "uiux",
        "uiux/UIUX_REVIEW.md",
        "UIUX Review",
        "Dated review snapshot (2026-08-12).",
    ),
    DocsIndexEntry(
        None,
        "superpowers/",
        "Plans and Specs",
        "Dated plan and spec history under `plans/` and `specs/`.",
    ),
    DocsIndexEntry(
        None,
        "../reports/",
        "Historical Reports",
        "Performance audits, Ragas evaluations, and quality reviews.",
    ),
)

DOCS_CATEGORY_LABELS: dict[str, str] = {
    "architecture": "Architecture",
    "ops": "Operations",
    "api": "API Reference",
    "redteam": "Red Team",
    "uiux": "UI/UX Review",
}

# Bulk dated history: linked as a directory, not enumerated file by file.
DOCS_INDEX_EXCLUDED_DIRS: frozenset[str] = frozenset({"superpowers"})


def _docs_index_producer(root: Path) -> str:
    docs_dir = root / "docs"
    if not docs_dir.is_dir():
        raise SyncError("docs/README.md: missing docs directory: docs/")

    covered = {
        entry.path
        for entry in DOCS_INDEX
        if not entry.path.endswith("/") and not entry.path.startswith("..")
    }
    on_disk: set[str] = set()
    for path in sorted(docs_dir.rglob("*")):
        if not path.is_file() or path.suffix not in {".md", ".json"}:
            continue
        rel = path.relative_to(docs_dir).as_posix()
        if rel == "README.md" or rel.split("/")[0] in DOCS_INDEX_EXCLUDED_DIRS:
            continue
        on_disk.add(rel)
    unlisted = sorted(on_disk - covered)
    gone = sorted(path for path in covered if not (docs_dir / path).exists())
    problems: list[str] = []
    if unlisted:
        problems.append(
            "unlisted doc file(s): "
            + ", ".join(f"docs/{path}" for path in unlisted)
            + " — add DOCS_INDEX entries in update_docs.py"
        )
    if gone:
        problems.append(
            "DOCS_INDEX entry(s) point to missing files: "
            + ", ".join(f"docs/{path}" for path in gone)
        )
    if problems:
        raise SyncError("docs/README.md: " + "; ".join(problems))
    for entry in DOCS_INDEX:
        if entry.path.endswith("/") and not entry.path.startswith(".."):
            if not (docs_dir / entry.path).is_dir():
                raise SyncError(
                    f"docs/README.md: index directory missing: docs/{entry.path}"
                )

    lines: list[str] = []
    sentinel = object()
    current: object = sentinel
    for entry in DOCS_INDEX:
        if entry.category != current:
            current = entry.category
            if entry.category is not None:
                label = DOCS_CATEGORY_LABELS.get(entry.category)
                if label is None:
                    raise SyncError(
                        "docs/README.md: unknown docs category "
                        f"{entry.category!r} — add DOCS_CATEGORY_LABELS"
                    )
                lines.append(f"- [**{label}**](./{entry.category}/)")
        link = entry.path if entry.path.startswith("..") else f"./{entry.path}"
        if entry.category is None:
            lines.append(f"- [**{entry.label}**]({link}): {entry.description}")
        else:
            lines.append(f"  - [{entry.label}]({link}): {entry.description}")
    return "\n".join(lines)


DOCS_README_DOC = MarkedDoc(
    relpath="docs/README.md",
    sections=(
        DocSection(
            "Docs Index",
            "DOCS_INDEX",
            _docs_index_producer,
            ("docs",),
        ),
    ),
)


# ---------------------------------------------------------------------------
# Generic marker-block sync (mirrors update_readme.sync_readme per document)
# ---------------------------------------------------------------------------


def _validate_markers(content: str, sections: tuple[DocSection, ...]) -> None:
    for section in sections:
        start, end = update_readme._marker_pair(section)
        for marker in (start, end):
            count = content.count(marker)
            if count != 1:
                raise SyncError(f"{section.name}: expected one {marker}, found {count}")


def _sync_marked_doc(root: Path, doc: MarkedDoc, check: bool) -> list[str]:
    path = root / doc.relpath
    if not path.is_file():
        raise SyncError(f"doc not found: {doc.relpath}")
    content = path.read_text(encoding="utf-8")
    _validate_markers(content, doc.sections)

    for section in doc.sections:
        missing = [source for source in section.sources if not (root / source).exists()]
        if missing:
            raise SyncError(
                f"{doc.relpath}: {section.name}: missing source(s): "
                f"{', '.join(missing)}"
            )

    expected = content
    drifted: list[str] = []
    for section in doc.sections:
        rendered = section.producer(root)
        expected = update_readme._replace_block(expected, section, rendered)
        if check and update_readme._block_text(content, section) != rendered:
            drifted.append(f"{doc.relpath}: {section.name} ({section.marker})")

    if check:
        return drifted
    if expected != content:
        update_readme._atomic_write(path, expected)
    return []


def sync_docs(root: Path, check: bool = False) -> list[str]:
    """Return drifted section labels in check mode; write converged content otherwise."""
    drifted = list(update_readme.sync_readme(root, check=check))
    drifted += _sync_marked_doc(root, SCRIPTS_README_DOC, check)
    drifted += _sync_marked_doc(root, DOCS_README_DOC, check)
    return drifted


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--write", action="store_true", help="Write synced content (default)."
    )
    mode.add_argument("--check", action="store_true", help="Report drift, never write.")
    parser.add_argument(
        "--root", type=Path, default=ROOT_DIR, help="Repo root (defaults to this repo)."
    )
    args = parser.parse_args(argv)

    try:
        drifted = sync_docs(args.root, check=args.check)
    except SyncError as exc:
        print(f"update_docs: {exc}", file=sys.stderr)
        return 2

    if args.check:
        if drifted:
            for section in drifted:
                print(f"drift: {section}")
            return 1
        print("docs are in sync (readme.md, scripts/README.md, docs/README.md)")
        return 0
    print("docs synced (readme.md, scripts/README.md, docs/README.md)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
