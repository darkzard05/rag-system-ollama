"""Compare FlashRank rerank variants on real retrieved candidate pools.

For each golden/fixed question the script builds the pipeline once (vector
cache hit expected), retrieves the hybrid candidate pool exactly like
``retrieve_and_rerank`` (BM25 + FAISS k=18, weighted RRF), then scores the
same pool with several Ranker variants (max_length / ONNX threads),
alternating rounds. Reports per-variant median latency, top-10 overlap vs
the production variant (ml384, 8 threads), and golden ``required_chunks``
presence in the variant top-10 (case-insensitive substring, same proxy as
``verify_full_pipeline``).

Usage:
    python scripts/benchmarks/bench_rerank_variants.py --rounds 3
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.append(str(ROOT))

from src.common.config import DEFAULT_EMBEDDING_MODEL  # noqa: E402
from src.common.logging_config import setup_logging  # noqa: E402
from src.core.model_loader import ModelManager  # noqa: E402
from src.core.rag_core import RAGSystem  # noqa: E402
from src.core.session import SessionManager  # noqa: E402

PDF_PATH = ROOT / "tests" / "data" / "2201.07520v1.pdf"
BASELINE = "ml384_t8_n18"

VARIANTS: list[tuple[str, int, int, int]] = [
    ("ml384_t8_n18", 384, 8, 18),
    ("ml384_t8_n12", 384, 8, 12),
    ("ml384_t8_n10", 384, 8, 10),
    ("ml256_t8_n12", 256, 8, 12),
    ("ml384_t12_n18", 384, 12, 18),
]


def _questions() -> list[tuple[str, list[str]]]:
    golden = json.loads(
        (ROOT / "tests/data/golden_set.json").read_text(encoding="utf-8")
    )
    out: list[tuple[str, list[str]]] = []
    seen: set[str] = set()
    for item in golden:
        if item.get("out_of_doc") or not item.get("required_chunks"):
            continue
        q = item["query"]
        if q not in seen:
            seen.add(q)
            out.append((q, [str(c) for c in item["required_chunks"]]))
    sys.path.insert(0, str(ROOT / "scripts/benchmarks"))
    from bench_query_latency import FIXED_QUESTIONS

    for q in FIXED_QUESTIONS:
        if q not in seen:
            seen.add(q)
            out.append((q, []))
    return out


def _build_rankers() -> dict[str, Any]:
    from core import resource_manager

    rankers: dict[str, Any] = {}
    for name, max_length, threads, _limit in VARIANTS:
        resource_manager.RERANKER_MAX_LENGTH = max_length
        resource_manager.RERANKER_ONNX_INTRA_OP_THREADS = threads
        rankers[name] = resource_manager._build_flashranker(
            resource_manager.RERANKER_MODEL_NAME
        )
    return rankers


async def _candidate_pool(bm25: Any, faiss: Any, query: str) -> list[Any]:
    from api.schemas import AggregatedSearchResult
    from common.config import ENSEMBLE_WEIGHTS
    from common.utils import doc_stable_id
    from core.retriever_factory import search_bm25_with_scores, search_faiss_with_scores
    from core.search_aggregator import AggregationStrategy, SearchResultAggregator

    k = 18
    results = await asyncio.gather(
        search_bm25_with_scores(bm25, query, k),
        search_faiss_with_scores(faiss, query, k),
    )
    source_results: dict[str, list[AggregatedSearchResult]] = {}
    doc_map: dict[str, Any] = {}
    for source, res in zip(("bm25", "faiss"), results, strict=True):
        nodes = []
        for doc in res:
            doc_id = doc_stable_id(doc)
            nodes.append(
                AggregatedSearchResult(
                    doc_id=doc_id,
                    content=doc.page_content,
                    score=float(doc.metadata.get("score") or 0.0),
                    node_id=source,
                    metadata=doc.metadata,
                )
            )
            doc_map.setdefault(doc_id, doc)
        if nodes:
            source_results[source] = nodes
    aggregated, _ = SearchResultAggregator().aggregate_results(
        source_results,
        strategy=AggregationStrategy.WEIGHTED_RRF,
        top_k=k,
        weights={"bm25": ENSEMBLE_WEIGHTS[0], "faiss": ENSEMBLE_WEIGHTS[1]},
    )
    return [doc_map[r.doc_id] for r in aggregated[:k] if r.doc_id in doc_map]


def _score(ranker: Any, query: str, texts: list[str]) -> list[int]:
    from flashrank import RerankRequest

    request = RerankRequest(
        query=query,
        passages=[{"id": i, "text": t} for i, t in enumerate(texts)],
    )
    results = ranker.rerank(request)
    ranked = sorted(results, key=lambda p: -float(p["score"]))
    return [int(p["id"]) for p in ranked]


async def main_async(rounds: int) -> dict[str, Any]:
    setup_logging(log_level="WARNING")
    session_id = f"rerank-variants-{int(datetime.now().timestamp())}"
    SessionManager.init_session(session_id=session_id)
    rag = RAGSystem(session_id=session_id)
    embedder = await ModelManager.get_embedder(DEFAULT_EMBEDDING_MODEL)
    await rag.build_pipeline(str(PDF_PATH), PDF_PATH.name, embedder)
    from core.pipeline_builder import prepare_query_config_or_build

    config = await prepare_query_config_or_build(
        session_id, None, build_fn=rag.build_pipeline
    )
    bm25 = config["configurable"].get("bm25_retriever")
    faiss = config["configurable"].get("faiss_retriever")
    if bm25 is None or faiss is None:
        raise RuntimeError("retrievers missing after build_pipeline")

    rankers = _build_rankers()
    questions = _questions()
    times: dict[str, list[float]] = {name: [] for name, _, _, _ in VARIANTS}
    limits: dict[str, int] = {name: limit for name, _, _, limit in VARIANTS}
    detail: list[dict[str, Any]] = []

    for query, required in questions:
        pool = await _candidate_pool(bm25, faiss, query)
        texts = [d.page_content for d in pool]
        orders: dict[str, list[int]] = {}
        for _ in range(rounds):
            for name, ranker in rankers.items():
                t0 = time.perf_counter()
                orders[name] = _score(ranker, query, texts[: limits[name]])
                times[name].append((time.perf_counter() - t0) * 1000.0)
        baseline_top10 = set(orders[BASELINE][:10])
        row: dict[str, Any] = {
            "query": query[:60],
            "candidates": len(texts),
            "variants": {},
        }
        for name, order in orders.items():
            top10_text = "\n".join(texts[i] for i in order[:10]).lower()
            row["variants"][name] = {
                "overlap10_vs_baseline": len(set(order[:10]) & baseline_top10),
                "required_hits": sum(1 for c in required if c.lower() in top10_text),
                "required_total": len(required),
            }
        detail.append(row)
        print(f"[q] {query[:50]!r} candidates={len(texts)}", flush=True)

    summary: dict[str, Any] = {}
    for name, vals in times.items():
        overlaps = [d["variants"][name]["overlap10_vs_baseline"] for d in detail]
        req_hit = sum(d["variants"][name]["required_hits"] for d in detail)
        req_total = sum(d["variants"][name]["required_total"] for d in detail)
        summary[name] = {
            "median_ms": round(statistics.median(vals), 1),
            "min_ms": round(min(vals), 1),
            "max_ms": round(max(vals), 1),
            "runs": len(vals),
            "mean_overlap10_vs_baseline": round(statistics.fmean(overlaps), 2),
            "required_hits": req_hit,
            "required_total": req_total,
        }
        print(
            f"{name:12s} median={summary[name]['median_ms']:7.1f}ms "
            f"overlap10={summary[name]['mean_overlap10_vs_baseline']:.2f} "
            f"required={req_hit}/{req_total}"
        )
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "rounds": rounds,
        "summary": summary,
        "detail": detail,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    report = asyncio.run(main_async(args.rounds))
    out_dir = ROOT / "reports"
    out_dir.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = out_dir / f"rerank_variants_{stamp}.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"artifact: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
