"""
NexusRAG 3-Way Hybrid Retrieval & Multi-Source Fusion Engine.
Fuses Qdrant Dense Vectors + Lucene-Smoothed BM25 + Knowledge Graph (GraphRAG) via Reciprocal Rank Fusion.
Supports tenant-isolated namespaces, incremental multi-document indexing, disk persistence, and clearing.
"""

import json
import os
import threading
from typing import Any, Dict, List, Optional

import numpy as np

try:
    from rank_bm25 import BM25Okapi
except ImportError:
    class BM25Okapi:
        def __init__(self, corpus):
            self.corpus = corpus
        def get_scores(self, query_tokens):
            scores = []
            q_set = set(query_tokens)
            for doc in self.corpus:
                scores.append(float(len(q_set.intersection(set(doc)))))
            return np.array(scores)

from backend.app.core.config import settings
from backend.app.core.logging import logger
from backend.app.services.retrieval.graph_store import GraphStoreService
from backend.app.services.retrieval.reranker import CrossEncoderReranker
from backend.app.services.retrieval.vector_store import VectorStoreService


class HybridRetrievalService:
    """
    Coordinates tenant-scoped multi-modal retrieval across:
    1. Dense Semantic Vectors (Qdrant Cloud / In-Memory filtered by tenant_id)
    2. Sparse Lexical Matching (BM25Okapi with Lucene Smoothing)
    3. Relational Triples & Subgraphs (GraphRAG Knowledge Graph)
    4. Cross-Encoder Reranking (FlashRank)
    """

    def __init__(
        self,
        vector_service: Optional[VectorStoreService] = None,
        graph_service: Optional[GraphStoreService] = None,
        reranker_service: Optional[CrossEncoderReranker] = None,
        persist_path: Optional[str] = None,
        tenant_id: str = "default",
    ):
        self.vector_store = vector_service or VectorStoreService()
        self.graph_store = graph_service or GraphStoreService()
        self.reranker = reranker_service or CrossEncoderReranker()
        self.persist_path = persist_path
        self.tenant_id = tenant_id
        self._lock = threading.RLock()

        self.child_chunks: List[Dict[str, Any]] = []
        self.parent_sections: Dict[str, Dict[str, Any]] = {}
        self.bm25: Optional[BM25Okapi] = None

        if self.persist_path:
            self._load_state()

    def _rebuild_bm25(self) -> None:
        if not self.child_chunks:
            self.bm25 = None
            return
        corpus_tokens = [c["content"].lower().split() for c in self.child_chunks]
        self.bm25 = BM25Okapi(corpus_tokens)
        if hasattr(self.bm25, "idf"):
            self.bm25.idf = {k: max(v, 0.25) for k, v in self.bm25.idf.items()}

    def _save_state(self) -> None:
        if not self.persist_path:
            return
        try:
            os.makedirs(os.path.dirname(self.persist_path) or ".", exist_ok=True)
            payload = {
                "tenant_id": self.tenant_id,
                "child_chunks": self.child_chunks,
                "parent_sections": self.parent_sections,
                "graph": self.graph_store.to_dict(),
            }
            with open(self.persist_path, "w", encoding="utf-8") as f:
                json.dump(payload, f)
        except Exception as e:
            logger.warning(f"Failed to persist index state for tenant '{self.tenant_id}': {e}")

    def _load_state(self) -> None:
        if not self.persist_path or not os.path.exists(self.persist_path):
            return
        try:
            with open(self.persist_path, "r", encoding="utf-8") as f:
                payload = json.load(f)
            self.child_chunks = payload.get("child_chunks", [])
            self.parent_sections = payload.get("parent_sections", {})
            self.graph_store.from_dict(payload.get("graph", {}))
            self._rebuild_bm25()
            if self.child_chunks and not settings.active_qdrant_url:
                self.vector_store.index_chunks(self.child_chunks, tenant_id=self.tenant_id)
            logger.info(
                f"Restored tenant '{self.tenant_id}' state: {len(self.child_chunks)} child chunks, "
                f"{len(self.parent_sections)} parent sections."
            )
        except Exception as e:
            logger.warning(f"Failed to load persisted index state for tenant '{self.tenant_id}': {e}")

    def build_index(
        self,
        child_chunks: List[Dict[str, Any]],
        parent_sections: Dict[str, Dict[str, Any]],
        append: bool = True,
    ) -> Dict[str, Any]:
        """Indexes chunks into BM25, tenant-scoped Qdrant, and GraphRAG."""
        if not child_chunks:
            return {"status": "empty", "indexed_chunks": 0, "graph_triples": 0}

        with self._lock:
            if append and self.child_chunks:
                chunk_by_id = {c["chunk_id"]: c for c in self.child_chunks}
                for c in child_chunks:
                    chunk_by_id[c["chunk_id"]] = c
                self.child_chunks = list(chunk_by_id.values())
                new_parents = {
                    pid: pdata for pid, pdata in parent_sections.items()
                    if pid not in self.parent_sections
                }
                self.parent_sections.update(parent_sections)
            else:
                if not append:
                    self.vector_store.clear_collection(tenant_id=self.tenant_id)
                    self.graph_store.clear()
                self.child_chunks = list(child_chunks)
                self.parent_sections = dict(parent_sections)
                new_parents = parent_sections

            self._rebuild_bm25()
            indexed_vectors = self.vector_store.index_chunks(child_chunks, tenant_id=self.tenant_id)
            graph_triples = self.graph_store.build_graph_from_sections(new_parents)
            self._save_state()

        logger.info(
            f"Tenant '{self.tenant_id}' index complete: {indexed_vectors} vectors upserted, "
            f"{len(self.child_chunks)} total chunks, {graph_triples} new graph relations."
        )
        return {
            "status": "success",
            "tenant_id": self.tenant_id,
            "indexed_chunks": len(child_chunks),
            "total_chunks": len(self.child_chunks),
            "parent_sections": len(self.parent_sections),
            "graph_triples": graph_triples,
        }

    def clear(self) -> None:
        """Clears only this tenant's chunks, BM25 index, Qdrant vectors, Knowledge Graph, and disk state."""
        with self._lock:
            self.child_chunks = []
            self.parent_sections = {}
            self.bm25 = None
            self.graph_store.clear()
            self.vector_store.clear_collection(tenant_id=self.tenant_id)
            if self.persist_path and os.path.exists(self.persist_path):
                try:
                    os.remove(self.persist_path)
                except Exception as e:
                    logger.warning(f"Failed to remove persisted state file: {e}")

    def sparse_search(self, query: str, top_k: int = settings.TOP_K_SPARSE) -> List[Dict[str, Any]]:
        """BM25 lexical search using clean query terms."""
        with self._lock:
            if not self.bm25 or not self.child_chunks:
                return []
            tokens = query.lower().split()
            scores = self.bm25.get_scores(tokens)
            top_indices = np.argsort(scores)[::-1][:top_k]

            results = []
            for rank, idx in enumerate(top_indices):
                if scores[idx] > 0:
                    chunk = self.child_chunks[idx].copy()
                    chunk["score"] = float(scores[idx])
                    chunk["rank"] = rank + 1
                    chunk["search_type"] = "sparse_bm25"
                    results.append(chunk)
            return results

    def hybrid_search(
        self,
        query: str,
        dense_query: Optional[str] = None,
        top_n: int = settings.TOP_N_RERANK,
        include_graph: bool = True,
    ) -> List[Dict[str, Any]]:
        """Executes tenant-isolated retrieval, fuses via RRF, reranks, and attaches Parent Section context."""
        if not self.child_chunks:
            return []

        clean_dense_query = dense_query or query

        dense_hits = self.vector_store.search(
            clean_dense_query,
            top_k=settings.TOP_K_VECTOR,
            tenant_id=self.tenant_id,
        )
        sparse_hits = self.sparse_search(query, top_k=settings.TOP_K_SPARSE)
        graph_hits = self.graph_store.search_subgraph(query, top_k=settings.TOP_K_GRAPH) if include_graph else []

        rrf_scores: Dict[str, float] = {}
        chunk_map: Dict[str, Dict[str, Any]] = {}
        k = settings.RRF_K

        for rank, item in enumerate(dense_hits):
            cid = item["chunk_id"]
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (k + rank + 1))
            chunk_map[cid] = item

        for rank, item in enumerate(sparse_hits):
            cid = item["chunk_id"]
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (k + rank + 1))
            if cid not in chunk_map:
                chunk_map[cid] = item

        for rank, item in enumerate(graph_hits):
            cid = item["chunk_id"]
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (k + rank + 1))
            if cid not in chunk_map:
                chunk_map[cid] = item

        sorted_cids = sorted(rrf_scores.keys(), key=lambda c: rrf_scores[c], reverse=True)
        candidate_chunks = []
        for cid in sorted_cids[:15]:
            c = chunk_map[cid].copy()
            c["rrf_score"] = rrf_scores[cid]
            candidate_chunks.append(c)

        reranked = self.reranker.rerank(query, candidate_chunks, top_n=top_n)

        with self._lock:
            for item in reranked:
                pid = item.get("parent_id")
                if pid and pid in self.parent_sections:
                    parent = self.parent_sections[pid]
                    item["parent_content"] = parent.get("content", "")
                    item["is_table"] = parent.get("metadata", {}).get("is_table", False)

        return reranked
