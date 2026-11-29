# Core pipeline bottleneck audit (2026-11-29)

Goal: find every bottleneck in the ingest and query paths, fix what can be
fixed without a quality or correctness tradeoff, and report measured deltas.

## Measurement setup

- PDF: `tests/data/2201.07520v1.pdf` (20 pages)
- Models: `nomic-embed-text-v2-moe`, `qwen3:4b-instruct-2507-q4_K_M`,
  `ms-marco-MultiBERT-L-12` (FlashRank ONNX, CPU)
- Harnesses: `bench_ingest_bottleneck.py`, `bench_doc_analysis.py`,
  `eval_quality.py --no-llm`, plus live `[INDEX][TIMING]`,
  `[RETRIEVE][TIMING]`, `[QUERY][TIMING]` log capture
- Cold ingest uses `ENABLE_VECTOR_CACHE=false`; each query uses a warm vector
  cache and a warm model preload.

## Baseline stages (current HEAD)

| Path | Stage | Measured | Share |
|------|-------|----------|-------|
| Ingest | PDF extraction | 6144 ms | 46% of 13.29 s cold build |
| Ingest | Chunk + sentence embedding | 7034 ms | 53% |
| Ingest | FAISS / BM25 / register | 147 ms | 1% |
| Query | FlashRank rerank | 2843 ms steady, 4699 ms first | ~80% of retrieve |
| Query | Search + aggregate | 3 to 94 ms | <1% |
| Query | Grade | 0.3 to 0.4 ms (short circuit) | ~0% |
| Query | LLM generate | 9057 to 12815 ms | model-bound |
| Query | TTFT | 1560 ms warm, 10493 ms racing preload | model-bound |

## Limiters from profiling

- Extraction: cProfile puts 8.4 s of 11.7 s in `pymupdf` layout/feature work
  and ONNX inference. The legacy parser is already enabled in `config.yml`
  (`use_layout: false`), so the expensive GNN path is off.
- Chunking: 556 unique sentence texts take 7147 ms in one Ollama embed call.
  Splitting into 2 or 4 concurrent calls gives 6710 ms and 6980 ms. Ollama
  serializes embed requests, so concurrency does not help.
- Rerank: 12 candidates of 950 to 1274 chars take 2823 to 4103 ms for one
  ONNX batch. Search is 3 ms. The cross-encoder is the whole limiter.

## Rejected optimizations (all measured, none kept)

| Candidate | Speed | Quality / correctness gate | Verdict |
|-----------|-------|----------------------------|---------|
| `RERANKER_MAX_LENGTH=256` | 2872 -> 1850 ms (-36%) on the same 12 candidates | P@1 0.333 -> 0.000, MRR 0.333 -> 0.167, context_recall 0.556 -> 0.639 but all golden top-1 missed | rejected |
| Rerank only RRF top 8 | 2840 -> 1850 ms (-35%) in the live query path | golden:3 context_recall 0.667 -> 0.333, top document p11 -> p4 | rejected |
| Split rerank into 3 sessions x 4 threads | 2896 -> 2192 ms (-24%) on the same 12 candidates | max score delta 0.80 from per-group padding | rejected |
| ONNX `ORT_PARALLEL`, 8 threads | 2897 -> 2939 ms (no gain) | score delta 0 | rejected |
| ONNX `ORT_PARALLEL`, 12 threads | 2897 -> 3338 ms (regression) | score delta 0 | rejected |
| Process-parallel PDF extraction (2 / 4 workers) | 8870 -> 8680 / 8780 ms (-1%) | 4 workers changed extracted text | rejected |
| More Ollama embed workers | prior 5-pair A/B 14.72 -> 15.21 s | identical output | rejected in prior run |

## Existing fixes already in HEAD

The decision trail in `decisions.tsv` records earlier accepted fixes for the
same stages: direct `langchain_text_splitters.character` import, query cache
and vector cache defaults, sequential PDF extraction, legacy parser, and
ONNX `intra_op_num_threads=8`. The rerank thread change was verified with a
real-pool A/B: 4572.3 ms -> 3901.2 ms cold median, zero score mismatches
(commit `3850225`).

## Conclusion

No new code change survived the quality and repeatability gates this run.
The remaining costs are model or parser inference: PDF layout/table detection,
Ollama sentence embedding, FlashRank cross-encoding, and Ollama generation.
Changing them requires a model, a prompt, or a quality tradeoff, not a local
code optimization. All tracked source files are unchanged.
