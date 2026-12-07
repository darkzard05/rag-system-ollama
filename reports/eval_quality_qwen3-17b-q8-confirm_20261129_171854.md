# RAG Answer Quality Evaluation Report

- Date: 2026-11-29T17:25:33
- PDF: tests/data/2201.07520v1.pdf
- Model: qwen3:1.7b-q8_0 / Embedder: nomic-embed-text-v2-moe
- num_predict: 2048 / num_ctx: 10240
- Truncation threshold: 1843.2 (0.9 x num_predict)
- --no-llm: False / testset_n: 5

## Aggregates

| Metric | Value |
| --- | --- |
| scorable_count (golden, 퇴화 제외) | 3 |
| P@1 | 0.3333 |
| MRR@5 | 0.3333 |
| context_recall (golden) | 0.5556 (3건) |
| latency_question_count | 9 |
| avg TTFT (s) | 19.8091 |
| avg TTFT e2e (s) | 19.8138 |
| avg TTFT setup (s) | 0.0044 |
| avg TTFT display (s) | 19.9494 |
| avg TTFT display e2e (s) | 19.9541 |
| avg TPS | 119.7587 |
| avg answer chars (display) | 742.2222 |
| avg answer chars (raw) | 949.7778 |
| avg eval_count | 1196.7778 |
| truncated ratio | 0.1111 (1건) |
| parse_failed / echo / over_budget | 1 / 2 / 0건 |
| overflow ratio | 0.0 (0건) |
| judge avg (1-5) | 3.0 (5건) |
| faithfulness avg (1-5) | 3.0 (5건) |
| eval_count missing | 0건 |
| display extraction failed | 0건 |

## Per-Question

| source | row | query | status | P@1 | MRR@5 | ctx_recall | TTFT(s) | TPS | eval_count | truncated | overflow | parse | echo | over_b | judge | faithfulness | max_rerank | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| golden | 1 | CM3 모델이 이미지를 학습할 때 사용하는 구체적인 원리와 토큰화 방식은 뭐야? 기존 DALL-E와는 어떤  | 포함 | 1 | 1.0 | 0.75 | 22.9577 | 146.6287 | 967 | 0 | 0 | 0 | 0 | 0 |  |  | 0.9938 |  |
| golden | 2 | 문서 내에서 언급된 모델의 파라미터 수와 학습 데이터셋의 규모는 어떻게 돼? | 포함 | 0 | 0.0 | 0.25 |  |  | 2048 | 1 | 0 | 1 | 0 | 0 |  |  | 0.0028 |  |
| golden | 3 | 이 논문의 핵심 기여점(Contribution) 3가지만 요약해줘. | 포함 | 0 | 0.0 | 0.6667 | 11.8237 | 41.4723 | 1071 | 0 | 0 | 0 | 0 | 0 |  |  | 0.9926 |  |
| golden | 4 | 안녕, 너는 누구니? | 제외됨 | None | None | None | 11.7893 | 444.0737 | 248 | 0 | 0 | 0 | 0 | 0 |  |  | 0.0034 |  |
| golden | 5 | 이미지 생성 모델의 최신 트렌드에 대해 알려줘. | 포함 | None | None | None | 19.2305 | 107.5788 | 1170 | 0 | 0 | 0 | 0 | 0 |  |  | 0.0012 | out-of-doc 스트레스 케이스 (문서 밖 질문, P@1=0 기대) |
| testset | 1 | CM3 모델은 어떤 종류의 모델을 기반으로 하고 있으며, 그 핵심 특징은 무엇인가요? | 포함 | None | None | None | 17.2194 | 37.0012 | 1469 | 0 | 0 | 0 | 1 | 0 | 3 | 3 | 0.9546 |  |
| testset | 2 | CM3 모델이 훈련된 데이터 세트는 어떤 내용을 포함하며, 그 데이터의 순서는 어떻게 되나요? | 포함 | None | None | None | 23.498 | 266.999 | 836 | 0 | 0 | 0 | 0 | 0 | 1 | 1 | 0.9768 |  |
| testset | 3 | CM3 모델은 어떤 데이터를 기반으로 훈련되었나요? | 포함 | None | None | None | 21.1211 | 202.9141 | 966 | 0 | 0 | 0 | 0 | 0 | 5 | 5 | 0.9725 |  |
| testset | 4 | CM3 모델의 훈련에 사용된 목적 함수는 무엇인가요? | 포함 | None | None | None | 22.5178 | 111.4825 | 1095 | 0 | 0 | 0 | 0 | 0 | 5 | 5 | 0.9819 |  |
| testset | 5 | Monte Melkonian의 정치적 성향과 정체성은 무엇인가요? | 포함 | None | None | None | 20.1044 | 43.9934 | 1149 | 0 | 0 | 0 | 1 | 0 | 1 | 1 | 0.0059 |  |

## Degenerate Questions

| row | reason |
| --- | --- |
| 4 | 빈 엔티티 (expected_key_entities=[]) |
