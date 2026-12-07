# RAG Answer Quality Evaluation Report

- Date: 2026-11-06T12:10:42
- PDF: tests/data/2201.07520v1.pdf
- Model: qwen3:4b-instruct-2507-q4_K_M / Embedder: nomic-embed-text-v2-moe
- num_predict: 2048 / num_ctx: 8192
- Truncation threshold: 1843.2 (0.9 x num_predict)
- --no-llm: False / testset_n: 5

## Aggregates

| Metric | Value |
| --- | --- |
| scorable_count (golden, 퇴화 제외) | 3 |
| P@1 | 0.0 |
| MRR@5 | 0.0833 |
| context_recall (golden) | 0.6389 (3건) |
| latency_question_count | 9 |
| avg TTFT (s) | 14.913 |
| avg TTFT e2e (s) | 15.0392 |
| avg TTFT setup (s) | 0.1262 |
| avg TTFT display (s) | 15.1178 |
| avg TTFT display e2e (s) | 15.244 |
| avg TPS | 40.8259 |
| avg answer chars (display) | 187.8889 |
| avg answer chars (raw) | 378.0 |
| avg eval_count | 184.6667 |
| truncated ratio | 0.0 (0건) |
| parse_failed / echo / over_budget | 0 / 0 / 0건 |
| overflow ratio | 0.0 (0건) |
| judge avg (1-5) | 4.4 (5건) |
| faithfulness avg (1-5) | 4.4 (5건) |
| eval_count missing | 0건 |
| display extraction failed | 0건 |

## Per-Question

| source | row | query | status | P@1 | MRR@5 | ctx_recall | TTFT(s) | TPS | eval_count | truncated | overflow | parse | echo | over_b | judge | faithfulness | max_rerank | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| golden | 1 | CM3 모델이 이미지를 학습할 때 사용하는 구체적인 원리와 토큰화 방식은 뭐야? 기존 DALL-E와는 어떤  | 포함 | 0 | 0.25 | 0.5 | 13.2375 | 49.9916 | 305 | 0 | 0 | 0 | 0 | 0 |  |  | 0.9245 |  |
| golden | 2 | 문서 내에서 언급된 모델의 파라미터 수와 학습 데이터셋의 규모는 어떻게 돼? | 포함 | 0 | 0.0 | 0.75 | 33.2006 | 48.516 | 216 | 0 | 0 | 0 | 0 | 0 |  |  | 0.0578 |  |
| golden | 3 | 이 논문의 핵심 기여점(Contribution) 3가지만 요약해줘. | 포함 | 0 | 0.0 | 0.6667 | 4.8177 | 46.6076 | 275 | 0 | 0 | 0 | 0 | 0 |  |  | 0.9162 |  |
| golden | 4 | 안녕, 너는 누구니? | 제외됨 | None | None | None | 37.0572 | 52.5524 | 27 | 0 | 0 | 0 | 0 | 0 |  |  | 0.0897 |  |
| golden | 5 | 이미지 생성 모델의 최신 트렌드에 대해 알려줘. | 포함 | None | None | None | 36.6374 | 46.1562 | 44 | 0 | 0 | 0 | 0 | 0 |  |  | 0.0648 | out-of-doc 스트레스 케이스 (문서 밖 질문, P@1=0 기대) |
| testset | 1 | CM3 모델은 어떤 종류의 모델을 기반으로 하고 있으며, 그 핵심 특징은 무엇인가요? | 포함 | None | None | None | 5.4433 | 40.4469 | 218 | 0 | 0 | 0 | 0 | 0 | 4 | 4 | 0.8388 |  |
| testset | 2 | CM3 모델이 훈련된 데이터 세트는 어떤 내용을 포함하며, 그 데이터의 순서는 어떻게 되나요? | 포함 | None | None | None | 6.0712 | 33.0972 | 190 | 0 | 0 | 0 | 0 | 0 | 4 | 4 | 0.843 |  |
| testset | 3 | CM3 모델은 어떤 데이터를 기반으로 훈련되었나요? | 포함 | None | None | None | 3.4354 | 32.8408 | 150 | 0 | 0 | 0 | 0 | 0 | 4 | 4 | 0.7912 |  |
| testset | 4 | CM3 모델의 훈련에 사용된 목적 함수는 무엇인가요? | 포함 | None | None | None | 6.1509 | 36.118 | 149 | 0 | 0 | 0 | 0 | 0 | 5 | 5 | 0.8829 |  |
| testset | 5 | Monte Melkonian의 정치적 성향과 정체성은 무엇인가요? | 포함 | None | None | None | 25.2227 | 33.6587 | 115 | 0 | 0 | 0 | 0 | 0 | 5 | 5 | 0.0964 |  |

## Degenerate Questions

| row | reason |
| --- | --- |
| 4 | 빈 엔티티 (expected_key_entities=[]) |
