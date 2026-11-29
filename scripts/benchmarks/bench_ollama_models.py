"""Direct Ollama model benchmark: TTFT, tokens/s, and JSON-output reliability.

Bypasses the RAG graph so that grade short-circuits, regeneration passes, and
retriever variance cannot contaminate a model-to-model comparison. Every model
receives the same prompt, the same options, one discarded warm-up call, and N
measured calls. Run against a running Ollama server.

Usage:
    python scripts/benchmarks/bench_ollama_models.py \
        --models qwen3:4b-instruct-2507-q4_K_M qwen3:0.6b --repeat 5
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import statistics
import time
from pathlib import Path
from typing import Any

import requests

BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")

SYSTEM_PROMPT = """당신은 문서 분석 전문가입니다. 제공된 [Context]만 근거로 답변하십시오.
[Context]에 없는 내용은 추측하지 말고 "제공된 문서에서 확인할 수 없습니다"라고 하십시오.
반드시 아래 JSON 객체만 출력하십시오. 다른 텍스트는 출력하지 마십시오.
{"final_answer": "<한국어 답변 500자 이상>", "citations": [{"doc_id": "<문서 id>", "anchor": "<핵심 키워드>"}]}"""

CONTEXT = """[doc:a1b2c3d4e5f60718] [section:모델 구조] [page:3] CM3은 13B 파라미터를 가진 causal language model이며, diffusion 기반 image generation을 위한 tokenization 방식을 사용한다. 이미지 토큰은 VQVAE-GAN으로 학습된 codebook에서 추출된다.
[doc:b2c3d4e5f6071829] [section:실험] [page:7] CM3은 zero-shot summarization과 entity linking에서 기존 모델 대비 향상된 성능을 보였다. 학습 데이터는 수 테라바이트 규모의 웹 텍스트와 이미지-텍스트 쌍으로 구성된다."""

QUESTION = "CM3 모델의 파라미터 수와 이미지 토큰화 방식을 설명하고, zero-shot 성능을 요약해 주세요."

OPTIONS: dict[str, Any] = {
    "num_ctx": 10240,
    "num_predict": 512,
    "temperature": 0.1,
    "top_p": 0.8,
}


def _call_once(model: str, timeout: int = 300) -> dict[str, Any]:
    """Perform one streaming chat call and return raw timing plus output."""
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"[Context]\n{CONTEXT}\n\n[Question]\n{QUESTION}",
            },
        ],
        "options": OPTIONS,
        "stream": True,
        "think": False,
        "keep_alive": "30m",
    }
    started = time.perf_counter()
    first_content: float | None = None
    last_content: float | None = None
    parts: list[str] = []
    final: dict[str, Any] = {}

    with requests.post(
        f"{BASE_URL}/api/chat", json=payload, stream=True, timeout=timeout
    ) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line:
                continue
            chunk = json.loads(line)
            content = chunk.get("message", {}).get("content") or ""
            if content:
                now = time.perf_counter()
                if first_content is None:
                    first_content = now
                last_content = now
                parts.append(content)
            if chunk.get("done"):
                final = chunk

    answer = "".join(parts)
    return {
        "answer": answer,
        "ttft_s": (first_content - started) if first_content is not None else None,
        "generation_s": (
            (last_content - first_content)
            if first_content is not None and last_content is not None
            else None
        ),
        "total_s": time.perf_counter() - started,
        "load_s": final.get("load_duration", 0) / 1e9,
        "prompt_eval_s": final.get("prompt_eval_duration", 0) / 1e9,
        "api_eval_s": final.get("eval_duration", 0) / 1e9,
        "eval_count": final.get("eval_count"),
    }


def _score_output(answer: str) -> dict[str, Any]:
    """Check whether the answer is usable by the RAG UI."""
    parsed: Any = None
    with contextlib.suppress(json.JSONDecodeError, TypeError):
        parsed = json.loads(answer)
    is_object = isinstance(parsed, dict)
    citations = parsed.get("citations") if is_object else None
    return {
        "json_ok": is_object,
        "answer_head": answer[:300],
        "has_final_answer": bool(is_object and parsed.get("final_answer")),
        "citations_ok": isinstance(citations, list) and len(citations) > 0,
        "answer_chars": len(str(parsed.get("final_answer", "")))
        if is_object
        else len(answer),
    }


def _stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "median": 0.0, "p95": 0.0}
    ordered = sorted(values)
    return {
        "mean": round(statistics.fmean(values), 3),
        "median": round(statistics.median(values), 3),
        "p95": round(ordered[max(0, (len(ordered) * 95 // 100) - 1)], 3),
    }


def benchmark_model(model: str, repeat: int) -> dict[str, Any]:
    """Warm up once, then measure `repeat` calls for a single model."""
    print(f"[{model}] warm-up...")
    _call_once(model)
    trials: list[dict[str, Any]] = []
    for i in range(repeat):
        trial = _call_once(model)
        trial.update(_score_output(trial["answer"]))
        trial.pop("answer", None)
        trials.append(trial)
        print(
            f"[{model}] trial {i + 1}/{repeat}: "
            f"ttft={(trial['ttft_s'] or 0):.2f}s tps="
            f"{(trial['eval_count'] or 0) / max(trial['generation_s'] or 1, 1e-6):.1f} "
            f"json_ok={trial['json_ok']}"
        )

    ttfts = [t["ttft_s"] for t in trials if t["ttft_s"] is not None]
    gens = [t["generation_s"] for t in trials if t["generation_s"] is not None]
    counts = [t["eval_count"] or 0 for t in trials]
    tps = [
        c / max(g, 1e-6)
        for c, g in zip(counts, [t["generation_s"] or 0 for t in trials], strict=True)
        if g > 0
    ]
    return {
        "model": model,
        "size": {
            "ttft_s": _stats(ttfts),
            "generation_s": _stats(gens),
            "tokens": _stats([float(c) for c in counts]),
            "tps": _stats(tps),
            "total_s": _stats([t["total_s"] for t in trials]),
            "load_s": _stats([t["load_s"] for t in trials]),
            "prompt_eval_s": _stats([t["prompt_eval_s"] for t in trials]),
        },
        "reliability": {
            "json_ok": sum(1 for t in trials if t["json_ok"]),
            "has_final_answer": sum(1 for t in trials if t["has_final_answer"]),
            "citations_ok": sum(1 for t in trials if t["citations_ok"]),
            "avg_answer_chars": round(
                statistics.fmean([t["answer_chars"] for t in trials]), 1
            ),
        },
        "trials": trials,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    results = [benchmark_model(model, args.repeat) for model in args.models]
    report = {
        "base_url": BASE_URL,
        "options": OPTIONS,
        "repeat": args.repeat,
        "results": results,
    }
    out_path = Path(args.out) if args.out else Path("reports/ollama_model_bench.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n=== SUMMARY ===")
    print(f"{'model':40} {'TTFT med':>9} {'TPS med':>8} {'JSON ok':>8} {'cite ok':>8}")
    for r in results:
        print(
            f"{r['model']:40} "
            f"{r['size']['ttft_s']['median']:9.2f} "
            f"{r['size']['tps']['median']:8.1f} "
            f"{r['reliability']['json_ok']:>3}/{args.repeat}   "
            f"{r['reliability']['citations_ok']:>3}/{args.repeat}"
        )
    print(f"\nReport: {out_path}")


if __name__ == "__main__":
    main()
