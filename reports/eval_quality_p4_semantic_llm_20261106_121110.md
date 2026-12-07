# RAG Answer Quality Evaluation Report

- Date: 2026-11-06T12:14:37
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
| MRR@5 | 0.1667 |
| context_recall (golden) | 0.5556 (3건) |
| latency_question_count | 9 |
| avg TTFT (s) | 7.5483 |
| avg TTFT e2e (s) | 7.6961 |
| avg TTFT setup (s) | 0.1479 |
| avg TTFT display (s) | 7.7567 |
| avg TTFT display e2e (s) | 7.9046 |
| avg TPS | 40.0431 |
| avg answer chars (display) | 177.6667 |
| avg answer chars (raw) | 378.8889 |
| avg eval_count | 193.0 |
| truncated ratio | 0.0 (0건) |
| parse_failed / echo / over_budget | 0 / 0 / 0건 |
| overflow ratio | 0.0 (0건) |
| judge avg (1-5) | 3.4 (5건) |
| faithfulness avg (1-5) | 3.4 (5건) |
| eval_count missing | 0건 |
| display extraction failed | 0건 |

## Per-Question

| source | row | query | status | P@1 | MRR@5 | ctx_recall | TTFT(s) | TPS | eval_count | truncated | overflow | parse | echo | over_b | judge | faithfulness | max_rerank | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| golden | 1 | CM3 모델이 이미지를 학습할 때 사용하는 구체적인 원리와 토큰화 방식은 뭐야? 기존 DALL-E와는 어떤  | 포함 | 0 | 0.5 | 0.5 | 2.777 | 44.1393 | 429 | 0 | 0 | 0 | 0 | 0 |  |  | 0.6045 |  |
| golden | 2 | 문서 내에서 언급된 모델의 파라미터 수와 학습 데이터셋의 규모는 어떻게 돼? | 포함 | 0 | 0.0 | 0.5 | 2.6051 | 40.631 | 257 | 0 | 0 | 0 | 0 | 0 |  |  | 0.4953 |  |
| golden | 3 | 이 논문의 핵심 기여점(Contribution) 3가지만 요약해줘. | 포함 | 0 | 0.0 | 0.6667 | 26.3723 | 40.0729 | 256 | 0 | 0 | 0 | 0 | 0 |  |  | 0.3117 |  |
| golden | 4 | 안녕, 너는 누구니? | 제외됨 | None | None | None | 32.2534 | 36.4905 | 27 | 0 | 0 | 0 | 0 | 0 |  |  | 0.2604 |  |
| golden | 5 | 이미지 생성 모델의 최신 트렌드에 대해 알려줘. | 포함 | None | None | None | 2.7894 | 35.7284 | 42 | 0 | 0 | 0 | 0 | 0 |  |  | 0.4937 | out-of-doc 스트레스 케이스 (문서 밖 질문, P@1=0 기대) |
| testset | 1 | CM3 모델은 어떤 종류의 모델을 기반으로 하고 있으며, 그 핵심 특징은 무엇인가요? | 포함 | None | None | None | 2.5904 | 41.2102 | 213 | 0 | 0 | 0 | 0 | 0 | 3 | 3 | 0.5974 |  |
| testset | 2 | CM3 모델이 훈련된 데이터 세트는 어떤 내용을 포함하며, 그 데이터의 순서는 어떻게 되나요? | 포함 | None | None | None | 2.5306 | 38.5225 | 268 | 0 | 0 | 0 | 0 | 0 | 4 | 4 | 0.5641 |  |
| testset | 3 | CM3 모델은 어떤 데이터를 기반으로 훈련되었나요? | 포함 | None | None | None | 1.8811 | 38.4982 | 111 | 0 | 0 | 0 | 0 | 0 | 1 | 1 | 0.6283 |  |
| testset | 4 | CM3 모델의 훈련에 사용된 목적 함수는 무엇인가요? | 포함 | None | None | None | 2.091 | 38.5469 | 72 | 0 | 0 | 0 | 0 | 0 | 4 | 4 | 0.5169 |  |
| testset | 5 | Monte Melkonian의 정치적 성향과 정체성은 무엇인가요? | 포함 | None | None | None | 24.2974 | 43.0389 | 89 | 0 | 0 | 0 | 0 | 0 | 5 | 5 | 0.2945 |  |

## Degenerate Questions

| row | reason |
| --- | --- |
| 4 | 빈 엔티티 (expected_key_entities=[]) |
