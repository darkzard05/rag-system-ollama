"""Compare FlashRank rerank variants on real retrieved candidate pools.

For each golden/fixed question the script builds the pipeline once (vector
cache hit expected) and retrieves the candidate pool with the production
fidelity of ``retrieve_and_rerank``: dynamic query weights (preprocess
signal classes), BM25 + FAISS k=18, reference-chunk drop, weighted RRF,
and the dynamic top-k selector (12 or 18 candidates). It then scores the
same pool with several Ranker variants (max_length / ONNX threads),
alternating rounds. Reports per-variant median latency, top-10 overlap vs
the production variant (derived from live config, not hardcoded), and
golden ``required_chunks`` presence in the variant top-10 (case-insensitive
substring, same proxy as ``verify_full_pipeline``).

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


def _production_variant() -> tuple[int, int]:
    """(max_length, threads) production currently runs, from live config."""
    from src.common.config import (
        RERANKER_MAX_LENGTH,
        RERANKER_ONNX_INTRA_OP_THREADS,
    )

    return RERANKER_MAX_LENGTH, RERANKER_ONNX_INTRA_OP_THREADS


def _variant_specs() -> list[tuple[str, int, int]]:
    """(name, max_length, threads); baseline mirrors live production config."""
    prod_ml, prod_threads = _production_variant()
    specs: list[tuple[str, int, int]] = [
        (f"prod_ml{prod_ml}_t{prod_threads}", prod_ml, prod_threads),
        ("ml384_t8", 384, 8),
        ("ml256_t8", 256, 8),
        ("ml192_t8", 192, 8),
        ("ml384_t12", 384, 12),
    ]
    # Dedupe while preserving order (production may equal a sweep point).
    seen: set[tuple[int, int]] = set()
    out: list[tuple[str, int, int]] = []
    for name, ml, th in specs:
        if (ml, th) in seen:
            continue
        seen.add((ml, th))
        out.append((name, ml, th))
    return out


BASELINE = _variant_specs()[0][0]
VARIANTS: list[tuple[str, int, int]] = _variant_specs()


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
    """Build one Ranker per variant, restoring production globals after.

    ``_build_flashranker`` reads module globals; mutating them without
    restoring poisons later pool builds in the same process (round-3
    finding). Save/restore around the whole sweep instead.
    """
    from core import resource_manager

    saved_length = resource_manager.RERANKER_MAX_LENGTH
    saved_threads = resource_manager.RERANKER_ONNX_INTRA_OP_THREADS
    rankers: dict[str, Any] = {}
    try:
        for name, max_length, threads in VARIANTS:
            resource_manager.RERANKER_MAX_LENGTH = max_length
            resource_manager.RERANKER_ONNX_INTRA_OP_THREADS = threads
            rankers[name] = resource_manager._build_flashranker(
                resource_manager.RERANKER_MODEL_NAME
            )
    finally:
        resource_manager.RERANKER_MAX_LENGTH = saved_length
        resource_manager.RERANKER_ONNX_INTRA_OP_THREADS = saved_threads
    return rankers


def _production_weights(query: str) -> dict[str, float]:
    """Mirror ``preprocess`` dynamic weighting (round-3 fidelity pin)."""
    from common.config import DYNAMIC_WEIGHTING_CONFIG, ENSEMBLE_WEIGHTS
    from common.query_signals import is_keyword_heavy_query, is_semantic_heavy_query

    weights = {"bm25": ENSEMBLE_WEIGHTS[0], "faiss": ENSEMBLE_WEIGHTS[1]}
    if DYNAMIC_WEIGHTING_CONFIG.get("enabled", True):
        kw = is_keyword_heavy_query(query)
        sem = is_semantic_heavy_query(query)
        if kw and not sem:
            kw_w = DYNAMIC_WEIGHTING_CONFIG.get("keyword_weight", 0.8)
            weights = {"bm25": kw_w, "faiss": round(1.0 - kw_w, 1)}
        elif sem and not kw:
            sm_w = DYNAMIC_WEIGHTING_CONFIG.get("semantic_weight", 0.8)
            weights = {"bm25": round(1.0 - sm_w, 1), "faiss": sm_w}
    return weights


async def _candidate_pool(bm25: Any, faiss: Any, query: str) -> list[Any]:
    """Production-faithful candidate pool for ``retrieve_and_rerank``."""
    from api.schemas import AggregatedSearchResult
    from common.config import DYNAMIC_TOP_K_CONFIG
    from common.utils import doc_stable_id
    from core.graph._retrieval import _drop_reference_results
    from core.retriever_factory import search_bm25_with_scores, search_faiss_with_scores
    from core.search_aggregator import AggregationStrategy, SearchResultAggregator

    k = 18
    results = await asyncio.gather(
        search_bm25_with_scores(bm25, query, k),
        search_faiss_with_scores(faiss, query, k),
    )
    by_source = {"bm25": results[0], "faiss": results[1]}
    by_source, _dropped = _drop_reference_results(by_source)
    source_results: dict[str, list[AggregatedSearchResult]] = {}
    doc_map: dict[str, Any] = {}
    for source, res in by_source.items():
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
        weights=_production_weights(query),
    )
    gap_threshold = float(DYNAMIC_TOP_K_CONFIG.get("gap_threshold", 0.0015))
    min_candidates = int(DYNAMIC_TOP_K_CONFIG.get("min_candidates", 12))
    max_candidates = int(DYNAMIC_TOP_K_CONFIG.get("max_candidates", 18))
    if len(aggregated) >= 10:
        score_gap = aggregated[0].aggregated_score - aggregated[9].aggregated_score
        dynamic_top_k = min_candidates if score_gap > gap_threshold else max_candidates
    else:
        dynamic_top_k = min_candidates
    return [
        doc_map[r.doc_id] for r in aggregated[:dynamic_top_k] if r.doc_id in doc_map
    ]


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
    times: dict[str, list[float]] = {name: [] for name, _, _ in VARIANTS}
    detail: list[dict[str, Any]] = []

    for query, required in questions:
        pool = await _candidate_pool(bm25, faiss, query)
        texts = [d.page_content for d in pool]
        orders: dict[str, list[int]] = {}
        for _ in range(rounds):
            for name, ranker in rankers.items():
                t0 = time.perf_counter()
                orders[name] = _score(ranker, query, texts)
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
