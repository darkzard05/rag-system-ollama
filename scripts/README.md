# RAG System Scripts Guide (스크립트 사용 가이드)

이 폴더는 RAG 시스템의 성능 측정, 품질 평가 및 유지보수를 위한 운영 도구들을 포함합니다. 모든 스크립트는 프로젝트 루트 디렉토리에서 실행하는 것을 권장합니다.

> **2026-09 정리:** 일회성 진단/검증 스크립트는 `scripts/archive/`로 이동했고, pytest 자격이 있는 것은 `tests/`로 승격했습니다. 이 README는 현재 운영 유지되는 스크립트만 나열합니다.

## 🚀 시작하기 전 설정

운영 스크립트는 `src` 패키지를 직접 참조하므로 실행 시 `src`를 모듈 경로에 노출해야 합니다.

### Windows (PowerShell)
```powershell
$env:PYTHONPATH="src"
python scripts/benchmarks/total_rag_perf.py
```

### Linux / macOS
```bash
export PYTHONPATH=src
python scripts/benchmarks/total_rag_perf.py
```

---

## 📊 성능 벤치마크 (`scripts/benchmarks/`)

시스템의 리소스 효율성과 처리 속도를 측정합니다.

<!-- SCRIPTS_BENCHMARKS_START -->
| 도구명 | 용도 |
| :--- | :--- |
| **`bench_doc_analysis.py`** | 문서 분석(인제스트) 단계별 소요 시간과 토큰 카운트 작업량 측정 — 단계별 wall time과 청킹 경로의 token-counting 작업을 reports/ JSON으로 기록 |
| **`bench_ingest_bottleneck.py`** | 콜드 문서 인제스트 측정(빌드 경로의 tokenizer 로드 포함) — 매 호출을 새 프로세스로 실행해 [INDEX][TIMING] 로그의 단계별 시간 + wall time 보고 |
| **`bench_query_latency.py`** | 쿼리 지연 시간 벤치마크 — 쿼리별 대기 시간/TTFT 분포 |
| **`bench_rerank_variants.py`** | 실제 검색 후보 풀에서 FlashRank 리랭크 변형 비교 — 프로덕션 충실도 검색(k=18, dynamic top-k) 후 max_length/ONNX threads 변형의 지연·품질 비교 |
| **`bench_stream_citations.py`** | 스트리밍 인용 경로 마이크로벤치 — citations_add 이벤트별/최종 배치의 병합·하이드레이션 시간 측정 (LLM/Streamlit 서버/PDF 불필요) |
| **`bench_stream_scroll.py`** | 실제 Streamlit 토큰 스트림 중 DOM 조회 측정 — 프로덕션 스크롤러 JS가 60 chunks 스트림 동안 만든 querySelector 호출 수 보고 |
| **`benchmark_aggregator.py`** | 벤치마크 결과 취합 — 보고서 집계 자료 |
| **`benchmark_reranker.py`** | 리랭커 성능 프로파일링 — 리랭킹 지연 시간 및 메모리 |
| **`compare_chunking_methods.py`** | Recursive vs 현재 설정(시맨틱/chonkie) 청킹 비교 — 청크 수·길이·토큰 p95 비교표 |
| **`compare_qwen_models.py`** | Qwen 모델 간 지연/품질 비교 — 모델별 벤치마크 비교표 |
| **`embedding_perf.py`** | 임베딩 모델별 생성 속도 비교 — 초당 임베딩 생성 수 (Tokens/sec) |
| **`parser_perf.py`** | PDF 마크다운 추출 엔진 속도 측정 — 페이지당 텍스트 추출 소요 시간 |
| **`quality_eval.py`** | 리랭커/품질 평가 벤치마크 — 리랭킹 지연 시간 및 품질 지표 |
| **`total_load_perf.py`** | 문서 로드/인덱싱 시간 측정 — 로드 소요 시간 및 메모리 점유율 |
| **`total_rag_perf.py`** | 전체 RAG 파이프라인 E2E 시간 측정 — 첫 토큰 생성 시간(TTFT) 및 전체 응답 시간 |
<!-- SCRIPTS_BENCHMARKS_END -->

> 과거 일회성 벤치마크(`benchmark_parallel_retrieval`, `benchmark_serialization`, `benchmark_streaming_sim`, `benchmark_ttft`, `test_retriever_leak` 등)는 `scripts/benchmarks/archive/`에 보관되어 있습니다.

---

## 🎯 품질 평가 (`scripts/evaluation/`)

RAG 시스템의 답변 정확도와 근거성을 정량적으로 평가합니다.

<!-- SCRIPTS_EVALUATION_START -->
| 도구명 | 용도 |
| :--- | :--- |
| **`check_f1_report.py`** | F1 라우팅 가중치 리포트 CI 자가 점검 — repro_h3_weights 리포트의 가중치 셀(BM25,FAISS)과 Misrouted 분보를 코드 열거 세트와 대조 |
| **`compare_configs.py`** | 설정별(가중치 등) 품질 비교 실험 |
| **`eval_advanced_retrieval.py`** | 검색/리랭킹 상세 지표 산출 |
| **`eval_grader.py`** | 답변 채점 도구 |
| **`eval_highlight_precision.py`** | 하이라이트 정밀도 평가 |
| **`eval_qa_trace.py`** | 실사용 Q&A 트레이스(.jsonl) 오프라인 평가 — logs/qa_trace.jsonl을 테스트셋과 조인, 선택적 judge 점수 후 reports/ JSON+Markdown 리포트 |
| **`eval_quality.py`** | 종합 품질 평가 하네스 |
| **`eval_retrieval.py`** | 검색 성능 지표 산출 |
| **`evaluate_diverse_questions.py`** | 다양한 질의 유형 평가 |
| **`gen_testset.py`** | PDF에서 Q&A 테스트셋 생성 |
| **`quick_eval.py`** | **[핵심]** 데일리 고속 품질 평가 — LLM 채점(1-5점)과 의미론적 유사도를 동시 측정해 개발 과정에서 가장 빠르게 품질 확인 |
| **`repro_h1_json.py`** | H1 Strict-JSON 실패 외부 재현 — config.yml v2.0 템플릿 로드 + 적대적 컨텍스트 7종 구성, Ollama 호출 불필요 |
| **`repro_h3_weights.py`** | H3 앙상블 동적 가중치 라우팅 외부 재현 — 실제 config.yml 라우팅 파라미터로 12개 질문(키워드형 6/의미형 6) 분류 + 가중치 히트맵 |
| **`repro_reference_citations.py`** | 짧은 키워드 쿼리의 참고문헌 섹션 인용 재현 — CM3 논문을 앱과 동일하게 빌드 후 쿼리별 검색 청크(page/section)와 최종 인용 페이로드 출력 |
| **`simple_eval.py`** | 간편 품질 점검 |
| **`test_breakpoint_06.py`** | H1 재현: 시맨틱 브레이크포인트 0.6의 과도한 파편화 검증 — similarity_threshold가 cosine distance로 오용되는 경로 분석 |
<!-- SCRIPTS_EVALUATION_END -->

> **Tip:** `quick_eval.py`는 LLM 채점(1-5점)과 의미론적 유사도를 동시에 측정하여 개발 과정에서 가장 빠르게 품질을 확인할 수 있는 도구입니다.

---

## 🛠️ 시스템 유지보수 (`scripts/maintenance/`)

CI·코드 품질·환경 관리를 위한 유틸리티입니다.

<!-- SCRIPTS_MAINTENANCE_START -->
| 도구명 | 용도 |
| :--- | :--- |
| **`capture_readme_shots.py`** | 실행 중인 Streamlit 앱에서 README 스크린샷 캡처 — headless 서버 기동, 픽스처 PDF 업로드, 이미지 + 캡처 매니페스트 기록 (Ollama/Playwright 필요) |
| **`check_imports.py`** | scripts/tests first-party import 스윕 백스톱 |
| **`check_push_refs.py`** | 체크아웃된 HEAD를 대상이 아닌 refspec의 푸시 거부 — pre-push stdin 리드(ref) 검증, 게이트되지 않은 트리의 푸시 차단 |
| **`check_tracked_files.py`** | git 추적되는 툴/에이전트 상태·시크릿·스크래치 덤프 차단 — denylist 기반 hygiene 게이트 (pre-push + 항상-on hygiene.yml) |
| **`ci_parity.py`** | 로컬 pre-push 훅과 GitHub Actions의 공유 게이트 러너 — static/security/tests/hygiene/nightly/extended/real 그룹 실행 |
| **`clean_artifacts.py`** | 로그/임시/캐시 정리 |
| **`export_openapi.py`** | API OpenAPI 스키마 내보내기 — docs/api/openapi.json (UTF-8, LF 직접 기록) |
| **`migrate_cache_v1_to_v2.py`** | 이전 캐시 형식을 최신 버전으로 변환 |
| **`run_ci_checks.py`** | Deprecated alias for the `--only tests` group in `ci_parity.py`; gate commands live in `ci_parity.py` |
| **`update_docs.py`** | 주요 문서 일괄 갱신/드리프트 점검 — readme.md, scripts/README.md, docs/README.md (야간 docs-drift 게이트가 --check 실행) |
| **`update_readme.py`** | README 자동 갱신 도구 — update_docs.py가 위임 호출하는 readme 블록 오너 |
| **`verify_ci_logic.py`** | CI 로직 사양 검증 |
| **`verify_integrity.py`** | 시스템 구성 요소 및 모델 파일 무결성 점검 |
| **`verify_requirements.py`** | requirements.txt 버전/상태 검증 |
<!-- SCRIPTS_MAINTENANCE_END -->

---

## 🔬 모델 검증 (`scripts/verification/`)

<!-- SCRIPTS_VERIFICATION_START -->
| 도구명 | 용도 |
| :--- | :--- |
| **`compare_build_completion.py`** | 기록된 빌드 트레이스를 완료 인디케이터 변형으로 리플레이 — BuildState/to_viewmodel 지표 출력, JSON은 DOM 체크의 입력 |
| **`formal_verify_autoscroll_latch.py`** | 채팅 자동 스크롤 래치의 유한 상태 형식 검증 — 이벤트 인터리빙 나열로 스트리밍 팔로업/스크롤 업 보존 속성 증명 |
| **`measure_ui_layout.py`** | 여러 뷰포트에서 렌더링된 메인 UI 레이아웃 측정 — 뷰포트별 JSON+PNG, 실제 브라우저 프레임과 비교 |
| **`probe_qwen3_thinking.py`** | Qwen3 모델 사고(reasoning) 동작 검증 |
| **`record_build_event_trace.py`** | fake embedder로 실제 BuildEvent 스트림 기록 — reports/ 트레이스는 완료 인디케이터 비교 하네스의 입력 |
| **`verify_full_pipeline.py`** | 실PDF+Ollama 풀 파이프라인 E2E (빌드 단계·aquery·스트리밍 인용). `--mode smoke`로 단축 |
<!-- SCRIPTS_VERIFICATION_END -->

---

## 🖥️ 루트 운영 도구

<!-- SCRIPTS_ROOT_TOOLS_START -->
| 도구명 | 용도 |
| :--- | :--- |
| **`gate_tail.py`** | 테일 + 위생 + 성능 게이트 스위트(Waves 1-3 집계) — 체크별 PASS/FAIL과 수치를 reports/tail_gate_*.md로 기록 |
| **`kill_streamlit.py`** | 실행 중인 Streamlit 프로세스 종료 |
| **`layout_probe.py`** | Streamlit 레이아웃 진단 운영 도구 |
| **`measure_stream_to_citation_gap.py`** | 스트리밍 완료 → 인용 페인팅 간격 측정 — 기존 하네스가 놓치는 포스트 스트림 finalize 간격(join-block → live persist → finalize → pdf finalize)의 사각지대를 측정 |
| **`measure_tail.py`** | 테일 지연 베이스라인 하네스 (읽기 전용) — seeded synthetic 턴 3회의 tail span 측정 후 reports/ JSON 기록 |
| **`verify_citation_tail.py`** | 인용 테일 검증 — 실제 PartialCitationScanner + merge_citations_add에 구조화 JSON 토큰 스트림 재생, mid-stream 첫 증분 인용 도착/병합 일치 확인 |
| **`verify_e2e_all.py`** | Streamlit E2E 통합 검증 (DOM/스크롤/입력) — `verify_dom_structure`·`verify_ui_scrolling`·`test_chat_scroll`를 대체 |
| **`visual_qa_automation.py`** | 시각적 QA 자동화 |
<!-- SCRIPTS_ROOT_TOOLS_END -->

---

## 📁 보관 (`scripts/archive/`)

일회성/라이브 의존 검증 스크립트가 여기 보관됩니다. 직접 실행을 전제로 하지 않으며, 재사용 시 참고용으로만 보존합니다.

- `test_embedding_v2.py`, `test_section_filtering.py`, `verify_chunking_efficiency.py` (라이브 Ollama/PDF 의존)
- `test_retriever_leak.py` (실제 RSS 메모리 검증 — `test_resource_eviction`이 mock으로 대체)
- 그 외 일회성 verify/평가 스크립트 13개

---

## 🔄 권장 워크플로우 (신규 문서 적용 시)

1.  **데이터 준비:** 평가할 PDF를 `tests/data/`에 배치.
2.  **테스트셋 생성:** `gen_testset.py`를 실행하여 질문-정답 쌍(CSV) 생성.
3.  **기본 품질 확인:** `quick_eval.py`를 실행하여 답변 품질 점수(Score) 확인.
4.  **성능 확인:** `total_rag_perf.py`를 실행하여 메모리 사용량이 허용 범위인지 확인.
5.  **정밀 분석:** 품질이 낮을 경우 `eval_advanced_retrieval.py`로 Faithfulness 등의 지표 상세 분석.

---

## 📂 결과 리포트 위치
모든 스크립트의 실행 결과(CSV, JSON, 리포트)는 프로젝트 루트의 **`reports/`** 폴더에 날짜별로 저장됩니다.
