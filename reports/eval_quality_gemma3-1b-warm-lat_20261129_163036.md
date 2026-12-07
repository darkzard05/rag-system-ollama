# RAG Answer Quality Evaluation Report

- Date: 2026-11-29T16:31:55
- PDF: tests/data/2201.07520v1.pdf
- Model: gemma3:1b / Embedder: nomic-embed-text-v2-moe
- num_predict: 2048 / num_ctx: 10240
- Truncation threshold: 1843.2 (0.9 x num_predict)
- --no-llm: False / testset_n: 0

## Aggregates

| Metric | Value |
| --- | --- |
| scorable_count (golden, 퇴화 제외) | 3 |
| P@1 | 0.3333 |
| MRR@5 | 0.3333 |
| context_recall (golden) | 0.5556 (3건) |
| latency_question_count | 4 |
| avg TTFT (s) | 5.3567 |
| avg TTFT e2e (s) | 5.3676 |
| avg TTFT setup (s) | 0.011 |
| avg TTFT display (s) | 5.4329 |
| avg TTFT display e2e (s) | 5.4439 |
| avg TPS | 106.3411 |
| avg answer chars (display) | 2514.75 |
| avg answer chars (raw) | 2537.25 |
| avg eval_count | 689.0 |
| truncated ratio | 0.25 (1건) |
| parse_failed / echo / over_budget | 1 / 2 / 1건 |
| overflow ratio | 0.0 (0건) |
| judge avg (1-5) | None (0건) |
| faithfulness avg (1-5) | None (0건) |
| eval_count missing | 0건 |
| display extraction failed | 0건 |

## Per-Question

| source | row | query | status | P@1 | MRR@5 | ctx_recall | TTFT(s) | TPS | eval_count | truncated | overflow | parse | echo | over_b | judge | faithfulness | max_rerank | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| golden | 1 | CM3 모델이 이미지를 학습할 때 사용하는 구체적인 원리와 토큰화 방식은 뭐야? 기존 DALL-E와는 어떤  | 포함 | 1 | 1.0 | 0.75 | 6.3253 | 107.7165 | 2048 | 1 | 0 | 1 | 1 | 1 |  |  | 0.9938 |  |
| golden | 2 | 문서 내에서 언급된 모델의 파라미터 수와 학습 데이터셋의 규모는 어떻게 돼? | 포함 | 0 | 0.0 | 0.25 | 5.5767 | 113.7455 | 27 | 0 | 0 | 0 | 0 | 0 |  |  | 0.0028 |  |
| golden | 3 | 이 논문의 핵심 기여점(Contribution) 3가지만 요약해줘. | 포함 | 0 | 0.0 | 0.6667 | 4.0401 | 106.6732 | 101 | 0 | 0 | 0 | 0 | 0 |  |  | 0.9926 |  |
| golden | 4 | 안녕, 너는 누구니? | 제외됨 | None | None | None | 5.4294 | 102.0379 | 2048 | 1 | 0 | 1 | 0 | 0 |  |  | 0.0034 |  |
| golden | 5 | 이미지 생성 모델의 최신 트렌드에 대해 알려줘. | 포함 | None | None | None | 5.4846 | 97.2294 | 580 | 0 | 0 | 0 | 1 | 0 |  |  | 0.0012 | out-of-doc 스트레스 케이스 (문서 밖 질문, P@1=0 기대) |

## Degenerate Questions

| row | reason |
| --- | --- |
| 4 | 빈 엔티티 (expected_key_entities=[]) |
