# RAG Answer Quality Evaluation Report

- Date: 2026-11-25T17:04:30
- PDF: C:\Users\DARKZA~1\AppData\Local\Temp\opencode\cm3_legacy_B.pdf
- Model: qwen3:4b-instruct-2507-q4_K_M / Embedder: nomic-embed-text-v2-moe
- num_predict: 2048 / num_ctx: 10240
- Truncation threshold: 1843.2 (0.9 x num_predict)
- --no-llm: True / testset_n: 5

## Aggregates

| Metric | Value |
| --- | --- |
| scorable_count (golden, 퇴화 제외) | 3 |
| P@1 | 0.3333 |
| MRR@5 | 0.3333 |
| context_recall (golden) | 0.6111 (3건) |
| latency_question_count | 9 |
| avg TTFT (s) | None |
| avg TTFT e2e (s) | None |
| avg TTFT setup (s) | 0.0065 |
| avg TTFT display (s) | None |
| avg TTFT display e2e (s) | None |
| avg TPS | None |
| avg answer chars (display) | 0.0 |
| avg answer chars (raw) | 0.0 |
| avg eval_count | None |
| truncated ratio | None (0건) |
| parse_failed / echo / over_budget | 0 / 0 / 0건 |
| overflow ratio | 0.0 (0건) |
| judge avg (1-5) | None (0건) |
| faithfulness avg (1-5) | None (0건) |
| eval_count missing | 9건 |
| display extraction failed | 0건 |

## Per-Question

| source | row | query | status | P@1 | MRR@5 | ctx_recall | TTFT(s) | TPS | eval_count | truncated | overflow | parse | echo | over_b | judge | faithfulness | max_rerank | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| golden | 1 | CM3 모델이 이미지를 학습할 때 사용하는 구체적인 원리와 토큰화 방식은 뭐야? 기존 DALL-E와는 어떤  | 포함 | 1 | 1.0 | 0.75 |  |  |  | 0 | 0 | 0 | 0 | 0 |  |  | 0.9938 |  |
| golden | 2 | 문서 내에서 언급된 모델의 파라미터 수와 학습 데이터셋의 규모는 어떻게 돼? | 포함 | 0 | 0.0 | 0.75 |  |  |  | 0 | 0 | 0 | 0 | 0 |  |  | 0.0026 |  |
| golden | 3 | 이 논문의 핵심 기여점(Contribution) 3가지만 요약해줘. | 포함 | 0 | 0.0 | 0.3333 |  |  |  | 0 | 0 | 0 | 0 | 0 |  |  | 0.9106 |  |
| golden | 4 | 안녕, 너는 누구니? | 제외됨 |  |  |  |  |  |  | 0 | 0 | 0 | 0 | 0 |  |  |  |  |
| golden | 5 | 이미지 생성 모델의 최신 트렌드에 대해 알려줘. | 포함 | None | None | None |  |  |  | 0 | 0 | 0 | 0 | 0 |  |  | 0.0019 | out-of-doc 스트레스 케이스 (문서 밖 질문, P@1=0 기대) |
| testset | 1 | CM3 모델은 어떤 종류의 모델을 기반으로 하고 있으며, 그 핵심 특징은 무엇인가요? | 포함 | None | None | None |  |  |  | 0 | 0 | 0 | 0 | 0 |  |  | 0.9546 |  |
| testset | 2 | CM3 모델이 훈련된 데이터 세트는 어떤 내용을 포함하며, 그 데이터의 순서는 어떻게 되나요? | 포함 | None | None | None |  |  |  | 0 | 0 | 0 | 0 | 0 |  |  | 0.9768 |  |
| testset | 3 | CM3 모델은 어떤 데이터를 기반으로 훈련되었나요? | 포함 | None | None | None |  |  |  | 0 | 0 | 0 | 0 | 0 |  |  | 0.9725 |  |
| testset | 4 | CM3 모델의 훈련에 사용된 목적 함수는 무엇인가요? | 포함 | None | None | None |  |  |  | 0 | 0 | 0 | 0 | 0 |  |  | 0.9819 |  |
| testset | 5 | Monte Melkonian의 정치적 성향과 정체성은 무엇인가요? | 포함 | None | None | None |  |  |  | 0 | 0 | 0 | 0 | 0 |  |  | 0.0042 |  |

## Degenerate Questions

| row | reason |
| --- | --- |
| 4 | 빈 엔티티 (expected_key_entities=[]) |
