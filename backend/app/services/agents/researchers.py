"""
NexusRAG Specialist Research & Context Grading Agents.
Executes parallel multi-source retrieval (Vector + Graph) and batched relevance grading.
"""

import concurrent.futures
import json
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field

try:
    from tavily import TavilyClient
except ImportError:
    TavilyClient = None

from backend.app.core.config import settings
from backend.app.core.llm import (
    genai_types,
    generate_content_with_cascade,
    get_genai_client,
    strip_json_fences,
)
from backend.app.core.logging import logger
from backend.app.services.retrieval.hybrid import HybridRetrievalService


class ChunkGrade(BaseModel):
    chunk_index: int = Field(description="1-based index of candidate chunk")
    is_relevant: bool = Field(description="True if chunk contains factual signal for answering user query")
    relevance_score: float = Field(description="Confidence score between 0.0 and 1.0")
    reasoning: str = Field(description="Short rationale for grade")


class GradeEvaluationReport(BaseModel):
    grades: List[ChunkGrade] = Field(default_factory=list)


class ResearchSpecialists:
    """Coordinates specialist research workers for Vector, Graph search, and Web Grounding."""

    def __init__(self, hybrid_service: HybridRetrievalService):
        self.hybrid_service = hybrid_service

    def _search_vector_worker(
        self,
        sub_tasks: List[str],
        hyde_expansion: str,
        include_graph: bool = True,
    ) -> List[Dict[str, Any]]:
        """Worker thread for Vector + BM25 Hybrid Retrieval."""
        chunks: List[Dict[str, Any]] = []
        seen = set()
        for sub_q in sub_tasks:
            dense_q = f"{sub_q} {hyde_expansion[:150]}"
            hits = self.hybrid_service.hybrid_search(
                query=sub_q,
                dense_query=dense_q,
                top_n=settings.TOP_N_RERANK,
                include_graph=include_graph,
            )
            for h in hits:
                cid = h.get("chunk_id")
                if cid not in seen:
                    seen.add(cid)
                    chunks.append(h)
        return chunks

    def _search_graph_worker(self, query: str) -> List[Dict[str, Any]]:
        """Worker thread for Knowledge Graph Subgraph Exploration."""
        try:
            return self.hybrid_service.graph_store.search_subgraph(query, top_k=settings.TOP_K_GRAPH)
        except Exception as e:
            logger.warning(f"Graph worker error: {e}")
            return []

    def execute_parallel_specialists(
        self,
        query: str,
        sub_tasks: List[str],
        hyde_expansion: str,
        enabled_specialists: Optional[List[str]] = None,
        is_summary: bool = False,
    ) -> Dict[str, Any]:
        """Executes active specialist workers (Vector, Graph, Web) simultaneously in parallel threads."""
        if enabled_specialists is None:
            enabled_specialists = ["vector", "graph"]

        results = {
            "doc_chunks": [],
            "graph_facts": [],
            "web_documents": [],
            "parallel_active": len(enabled_specialists) > 1,
        }

        if (is_summary or "summary" in query.lower() or "from the above document" in query.lower()) and self.hybrid_service.parent_sections:
            for pid, pdata in list(self.hybrid_service.parent_sections.items())[:6]:
                results["doc_chunks"].append({
                    "chunk_id": f"summary_{pid}",
                    "content": pdata.get("content", "")[:600],
                    "parent_content": pdata.get("content", ""),
                    "metadata": pdata.get("metadata", {}),
                    "relevance_score": 0.98,
                    "is_relevant": True,
                    "grading_reason": "Executive document structural context",
                })

        # Avoid querying the Knowledge Graph twice when both vector and graph workers run
        graph_worker_active = "graph" in enabled_specialists

        futures = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
            if "vector" in enabled_specialists and not results["doc_chunks"]:
                futures["vector"] = executor.submit(
                    self._search_vector_worker,
                    sub_tasks,
                    hyde_expansion,
                    not graph_worker_active,
                )
            if graph_worker_active:
                futures["graph"] = executor.submit(self._search_graph_worker, query)
            if "web" in enabled_specialists:
                futures["web"] = executor.submit(self.execute_web_search, query)

            for name, fut in futures.items():
                try:
                    res = fut.result(timeout=10)
                    if name == "vector":
                        results["doc_chunks"].extend(res)
                    elif name == "graph":
                        results["graph_facts"].extend(res)
                    elif name == "web":
                        results["web_documents"].extend(res)
                except Exception as e:
                    logger.warning(f"Specialist '{name}' parallel worker error: {e}")

        return results

    def execute_vector_graph_search(
        self, sub_tasks: List[str], hyde_expansion: str
    ) -> List[Dict[str, Any]]:
        """Fallback compatibility wrapper for hybrid retrieval."""
        return self._search_vector_worker(sub_tasks, hyde_expansion, include_graph=True)

    def grade_context_batch(
        self, query: str, candidate_chunks: List[Dict[str, Any]]
    ) -> Tuple[List[Dict[str, Any]], bool]:
        """
        Grades candidate chunks in 1 batched LLM judge call.
        Preserves pre-validated web/summary hits and falls back to lexical overlap if LLM is unavailable.
        """
        if not candidate_chunks:
            return [], True

        q_lower = query.lower()
        if any(c.get("relevance_score", 0) >= 0.95 for c in candidate_chunks) or any(
            w in q_lower for w in ["summary", "overview", "from the above document", "from this document"]
        ):
            return candidate_chunks, False

        graded_results: List[Dict[str, Any]] = []
        llm_succeeded = False

        if get_genai_client() and genai_types is not None:
            formatted_chunks = "\n\n".join([
                f"--- [Chunk {idx + 1} | Source: {c.get('metadata', {}).get('source', 'doc')}] ---\n{c['content']}"
                for idx, c in enumerate(candidate_chunks)
            ])
            prompt = (
                "You are an impartial, strict relevance evaluator.\n"
                f"User Question: {query}\n\n"
                f"Candidate Context Chunks:\n{formatted_chunks}\n\n"
                f"For each of the {len(candidate_chunks)} chunks, evaluate chunk_index, is_relevant, relevance_score (0.0 to 1.0), and reasoning."
            )
            cfg = genai_types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=GradeEvaluationReport,
            )
            raw_text = generate_content_with_cascade(prompt, config=cfg, context_label="ContextGrader")
            if raw_text:
                try:
                    parsed = json.loads(strip_json_fences(raw_text))
                    grades = parsed.get("grades", [])
                    grade_map = {g.get("chunk_index", i + 1): g for i, g in enumerate(grades)}
                    llm_succeeded = True

                    for idx, chunk in enumerate(candidate_chunks):
                        info = grade_map.get(idx + 1, {})
                        score = float(info.get("relevance_score", 0.75))
                        is_rel = bool(info.get("is_relevant", True))
                        reason = info.get("reasoning", "Batched evaluation")

                        c = chunk.copy()
                        c["relevance_score"] = score
                        c["is_relevant"] = is_rel
                        c["grading_reason"] = reason

                        if is_rel and score >= settings.RELEVANCE_THRESHOLD:
                            graded_results.append(c)
                except Exception as e:
                    logger.warning(f"Grading JSON parse notice: {e}")

        if not llm_succeeded:
            stop_words = {"what", "is", "the", "a", "an", "in", "to", "for", "and", "of", "on", "by", "with"}
            q_terms = {w for w in query.lower().split() if w not in stop_words} or set(query.lower().split())

            for c in candidate_chunks:
                if c.get("metadata", {}).get("is_web"):
                    graded_results.append(c)
                    continue
                doc_terms = set(c["content"].lower().split())
                overlap = len(q_terms.intersection(doc_terms))
                score = min(1.0, round(overlap / max(1, len(q_terms)), 2))
                is_rel = overlap > 0 and score >= 0.25

                chunk = c.copy()
                chunk["relevance_score"] = score
                chunk["is_relevant"] = is_rel
                chunk["grading_reason"] = f"Lexical overlap ({overlap} matches)"
                if is_rel:
                    graded_results.append(chunk)

        return graded_results, len(graded_results) == 0

    def execute_web_search(self, query: str) -> List[Dict[str, Any]]:
        """Executes query rewriting and live web research using Tavily API."""
        if not settings.active_tavily_key or TavilyClient is None:
            return []

        search_query = query
        if get_genai_client():
            rewritten = generate_content_with_cascade(
                f"Rewrite this question into a clean search query for web retrieval:\nQuestion: {query}\nSearch Query:",
                context_label="WebQueryRewrite",
            )
            if rewritten:
                search_query = rewritten.replace('"', "")

        web_results = []
        try:
            tavily = TavilyClient(api_key=settings.active_tavily_key)
            resp = tavily.search(query=search_query, search_depth="basic", max_results=4)
            for idx, r in enumerate(resp.get("results", [])):
                web_results.append({
                    "chunk_id": f"tavily_web_{idx}",
                    "content": f"Title: {r.get('title', '')}\nSnippet: {r.get('content', '')}",
                    "parent_content": f"Title: {r.get('title', '')}\nSnippet: {r.get('content', '')}\nURL: {r.get('url', '')}",
                    "metadata": {
                        "source": f"Web Grounding: {r.get('url', 'web')}",
                        "page": 1,
                        "url": r.get("url", ""),
                        "is_web": True,
                    },
                    "relevance_score": 0.90,
                    "is_relevant": True,
                })
        except Exception as e:
            logger.warning(f"Tavily search error: {e}")

        return web_results
