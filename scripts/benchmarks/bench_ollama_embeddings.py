"""Direct Ollama embedding benchmark: dimension and latency.

Measures a fixed query text and a fixed batch of chunk-sized texts against the
`/api/embed` endpoint with one discarded warm-up call. Use it alongside
`eval_quality.py --no-llm`, which measures retrieval quality for the same model.

Usage:
    python scripts/benchmarks/bench_ollama_embeddings.py \
        --models nomic-embed-text-v2-moe mxbai-embed-large --repeat 10
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path
from typing import Any

import requests

BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")

QUERY_TEXT = "CM3 모델의 이미지 토큰화 방식은 무엇인가요?"
CHUNK_TEXTS = [
    (
        "CM3은 causal masking language model이며, image token은 VQVAE-GAN "
        "codebook에서 추출된다. zero-shot summarization과 entity linking에서 "
        "향상된 성능을 보였다. " * 3
    )
    for _ in range(8)
]


def _embed(model: str, texts: list[str], timeout: int = 300) -> dict[str, Any]:
    started = time.perf_counter()
    response = requests.post(
        f"{BASE_URL}/api/embed",
        json={"model": model, "input": texts, "keep_alive": "30m"},
        timeout=timeout,
    )
    elapsed = time.perf_counter() - started
    response.raise_for_status()
    payload = response.json()
    embeddings = payload.get("embeddings") or []
    return {
        "elapsed_s": elapsed,
        "count": len(embeddings),
        "dim": len(embeddings[0]) if embeddings else 0,
    }


def _stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "median": 0.0, "p95": 0.0}
    ordered = sorted(values)
    return {
        "mean": round(statistics.fmean(values), 4),
        "median": round(statistics.median(values), 4),
        "p95": round(ordered[max(0, len(ordered) * 95 // 100 - 1)], 4),
    }


def benchmark_model(model: str, repeat: int) -> dict[str, Any]:
    """Warm up once, then measure query and batch embedding latency."""
    print(f"[{model}] warm-up...")
    warm = _embed(model, [QUERY_TEXT])
    query_times: list[float] = []
    batch_times: list[float] = []
    for i in range(repeat):
        query = _embed(model, [QUERY_TEXT])
        batch = _embed(model, CHUNK_TEXTS)
        query_times.append(query["elapsed_s"])
        batch_times.append(batch["elapsed_s"])
        print(
            f"[{model}] trial {i + 1}/{repeat}: "
            f"query={query['elapsed_s']:.3f}s batch8={batch['elapsed_s']:.3f}s"
        )
    dim = warm["dim"]
    batch_per_text = [t / len(CHUNK_TEXTS) for t in batch_times]
    return {
        "model": model,
        "dimension": dim,
        "query_s": _stats(query_times),
        "batch8_s": _stats(batch_times),
        "batch_per_text_s": _stats(batch_per_text),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--repeat", type=int, default=8)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    results = [benchmark_model(model, args.repeat) for model in args.models]
    report = {
        "base_url": BASE_URL,
        "repeat": args.repeat,
        "chunk_texts": len(CHUNK_TEXTS),
        "results": results,
    }
    out_path = Path(args.out) if args.out else Path("reports/ollama_embed_bench.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n=== SUMMARY ===")
    print(
        f"{'model':32} {'dim':>6} {'query med':>10} {'batch8 med':>11} {'per text':>10}"
    )
    for r in results:
        print(
            f"{r['model']:32} {r['dimension']:6} "
            f"{r['query_s']['median']:10.4f} {r['batch8_s']['median']:11.4f} "
            f"{r['batch_per_text_s']['median']:10.4f}"
        )
    print(f"\nReport: {out_path}")


if __name__ == "__main__":
    main()
