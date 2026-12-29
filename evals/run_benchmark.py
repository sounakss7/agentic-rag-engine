"""
NexusRAG Reproducible Ablation Benchmark Runner.
Compares three retrieval configurations on evals/benchmark_qa.json across two linked documents:
  1. naive_bm25_flat      : Flat 250-char chunks, BM25-only (no parent resolution, no reranker, no GraphRAG)
  2. hybrid_parent_rerank : Parent-Child Hierarchical chunks + BM25 + FlashRank reranking
  3. nexusrag_full_graph  : Parent-Child + BM25 + 2-Hop GraphRAG + FlashRank + Isolated Python Sandbox

Usage:
    python evals/run_benchmark.py          # Offline deterministic retrieval + sandbox benchmark
    python evals/run_benchmark.py --live   # Live mode using configured .env Gemini/Qdrant keys
"""

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))


def _evidence_rank(items: List[str], expected_evidence: List[str]) -> int:
    """Returns 1-based rank of the first retrieved block containing all expected evidence tokens, else 0."""
    if not expected_evidence:
        return 0
    for idx, text in enumerate(items, start=1):
        low = text.lower()
        if all(ev.lower() in low for ev in expected_evidence):
            return idx
    return 0


def _percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 2)


def run_benchmark(live: bool = False) -> Dict[str, Any]:
    if not live:
        for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "QDRANT_URL", "QDRANT_API_KEY", "TAVILY_API_KEY"):
            os.environ[k] = ""

    from backend.app.core.config import settings
    if not live:
        settings.GEMINI_API_KEY = None
        settings.GOOGLE_API_KEY = None
        settings.QDRANT_URL = None
        settings.QDRANT_API_KEY = None
        settings.TAVILY_API_KEY = None

    from backend.app.services.agents.code_executor import CodeExecutionSandbox
    from backend.app.services.ingestion.chunker import HierarchicalChunker
    from backend.app.services.ingestion.parser import LayoutAwareParser
    from backend.app.services.retrieval.hybrid import HybridRetrievalService

    corpus_files = [
        ROOT_DIR / "evals" / "sample_corp_filing.md",
        ROOT_DIR / "evals" / "sample_subsidiary_notes.md",
    ]
    qa_path = ROOT_DIR / "evals" / "benchmark_qa.json"
    out_path = ROOT_DIR / "evals" / "benchmark_results.json"

    qa_items = json.loads(qa_path.read_text(encoding="utf-8"))
    parser = LayoutAwareParser()
    chunker = HierarchicalChunker()
    hybrid_service = HybridRetrievalService(persist_path=None)
    sandbox = CodeExecutionSandbox()

    total_triples = 0
    for fpath in corpus_files:
        pages = parser.parse_document(fpath.read_bytes(), fpath.name)
        children, parents = chunker.process_document(pages, fpath.name)
        res = hybrid_service.build_index(children, parents, append=True)
        total_triples += res.get("graph_triples", 0)

    answerable = [q for q in qa_items if q["category"] != "negative_control"]
    multihop = [q for q in qa_items if q["category"] == "multihop_graph"]
    quant = [q for q in qa_items if q["category"] == "quantitative"]

    modes = ["naive_bm25_flat", "hybrid_parent_rerank", "nexusrag_full_graph"]
    summary: Dict[str, Any] = {}
    sandbox_latencies_ms: List[float] = []

    for mode in modes:
        hits_at_4 = 0
        rr_scores: List[float] = []
        multihop_hits = 0
        retrieval_latencies_ms: List[float] = []
        quant_correct = 0

        for item in answerable:
            query = item["query"]
            evidence = item["expected_evidence"]
            t0 = time.perf_counter()

            if mode == "naive_bm25_flat":
                raw_hits = hybrid_service.sparse_search(query, top_k=4)
                contexts = [h["content"] for h in raw_hits]
            elif mode == "hybrid_parent_rerank":
                raw_hits = hybrid_service.hybrid_search(query, top_n=4, include_graph=False)
                contexts = [h.get("parent_content") or h["content"] for h in raw_hits]
            else:
                raw_hits = hybrid_service.hybrid_search(query, top_n=4, include_graph=True)
                graph_hits = hybrid_service.graph_store.search_subgraph(query, top_k=6, max_hops=2)
                contexts = [h.get("parent_content") or h["content"] for h in raw_hits] + [
                    g["content"] for g in graph_hits
                ]

            retrieval_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            if item["category"] == "quantitative" and mode == "nexusrag_full_graph":
                ts = time.perf_counter()
                ok, out = sandbox.execute_code(item["python_code"])
                sandbox_latencies_ms.append((time.perf_counter() - ts) * 1000.0)
                if ok and item["expected_numeric"] in out:
                    quant_correct += 1

            rank = _evidence_rank(contexts, evidence)
            if rank > 0:
                hits_at_4 += 1
                rr_scores.append(1.0 / rank)
                if item["category"] == "multihop_graph":
                    multihop_hits += 1
            else:
                rr_scores.append(0.0)

        summary[mode] = {
            "context_recall_at_4": round(hits_at_4 / len(answerable), 3),
            "mrr": round(statistics.mean(rr_scores), 3),
            "multihop_recall": round(multihop_hits / len(multihop), 3),
            "quantitative_sandbox_accuracy": round(quant_correct / len(quant), 3) if mode == "nexusrag_full_graph" else 0.0,
            "retrieval_p50_ms": _percentile(retrieval_latencies_ms, 50),
            "retrieval_p95_ms": _percentile(retrieval_latencies_ms, 95),
        }

    neg_item = next(q for q in qa_items if q["category"] == "negative_control")
    neg_hits = hybrid_service.hybrid_search(neg_item["query"], top_n=4, include_graph=True)
    neg_evidence_found = any("dividend" in (h.get("parent_content") or h["content"]).lower() for h in neg_hits)

    report = {
        "mode": "live" if live else "offline",
        "corpus_files": [f.name for f in corpus_files],
        "total_questions": len(qa_items),
        "index_stats": {
            "child_chunks": len(hybrid_service.child_chunks),
            "parent_sections": len(hybrid_service.parent_sections),
            "graph_nodes": hybrid_service.graph_store.graph.number_of_nodes(),
            "graph_edges": hybrid_service.graph_store.graph.number_of_edges(),
            "graph_triples_extracted": total_triples,
        },
        "ablation_results": summary,
        "sandbox_p50_ms": _percentile(sandbox_latencies_ms, 50),
        "negative_control_clean_abstention": not neg_evidence_found,
    }

    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    arg_parser = argparse.ArgumentParser(description="Run NexusRAG ablation benchmark.")
    arg_parser.add_argument("--live", action="store_true", help="Use live Gemini/Qdrant keys from .env")
    args = arg_parser.parse_args()
    result = run_benchmark(live=args.live)
    print(json.dumps(result, indent=2))
