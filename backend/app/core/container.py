"""
Lazy-loaded, multi-tenant ServiceContainer and Async Ingestion Job Queue for NexusRAG.
Shares expensive vector/reranker clients while isolating chunks, BM25, graphs, and jobs per tenant.
"""

import concurrent.futures
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.app.core.config import settings
from backend.app.services.agents.orchestrator import NexusOrchestrator
from backend.app.services.evaluation.evaluator import NexusEvaluator
from backend.app.services.ingestion.chunker import HierarchicalChunker
from backend.app.services.ingestion.parser import LayoutAwareParser
from backend.app.services.retrieval.hybrid import HybridRetrievalService
from backend.app.services.retrieval.reranker import CrossEncoderReranker
from backend.app.services.retrieval.vector_store import VectorStoreService


class ServiceContainer:
    """Holds shared engines and per-tenant retrieval/orchestration namespaces + async job workers."""

    def __init__(self, tenant_data_dir: Optional[str] = None, persist_enabled: bool = True) -> None:
        self._tenant_data_dir = settings.TENANT_DATA_DIR if tenant_data_dir is None else tenant_data_dir
        self._persist_enabled = persist_enabled

        self._lock = threading.RLock()
        self._parser: Optional[LayoutAwareParser] = None
        self._chunker: Optional[HierarchicalChunker] = None
        self._vector_store: Optional[VectorStoreService] = None
        self._reranker: Optional[CrossEncoderReranker] = None
        self._evaluator: Optional[NexusEvaluator] = None

        self._tenant_hybrids: Dict[str, HybridRetrievalService] = {}
        self._tenant_orchestrators: Dict[str, NexusOrchestrator] = {}

        self._job_executor = concurrent.futures.ThreadPoolExecutor(max_workers=4, thread_name_prefix="ingest-job")
        self._jobs: Dict[str, Dict[str, Any]] = {}

    @property
    def parser(self) -> LayoutAwareParser:
        if self._parser is None:
            self._parser = LayoutAwareParser()
        return self._parser

    @property
    def chunker(self) -> HierarchicalChunker:
        if self._chunker is None:
            self._chunker = HierarchicalChunker()
        return self._chunker

    @property
    def vector_store(self) -> VectorStoreService:
        if self._vector_store is None:
            self._vector_store = VectorStoreService()
        return self._vector_store

    @property
    def reranker(self) -> CrossEncoderReranker:
        if self._reranker is None:
            self._reranker = CrossEncoderReranker()
        return self._reranker

    @property
    def evaluator(self) -> NexusEvaluator:
        if self._evaluator is None:
            self._evaluator = NexusEvaluator()
        return self._evaluator

    def _tenant_persist_path(self, tenant_id: str) -> Optional[str]:
        if not self._persist_enabled:
            return None
        return str(Path(self._tenant_data_dir) / tenant_id / "index_state.json")

    def get_hybrid_service(self, tenant_id: str = "default") -> HybridRetrievalService:
        with self._lock:
            if tenant_id not in self._tenant_hybrids:
                self._tenant_hybrids[tenant_id] = HybridRetrievalService(
                    vector_service=self.vector_store,
                    reranker_service=self.reranker,
                    persist_path=self._tenant_persist_path(tenant_id),
                    tenant_id=tenant_id,
                )
            return self._tenant_hybrids[tenant_id]

    def get_orchestrator(self, tenant_id: str = "default") -> NexusOrchestrator:
        with self._lock:
            if tenant_id not in self._tenant_orchestrators:
                hs = self.get_hybrid_service(tenant_id)
                self._tenant_orchestrators[tenant_id] = NexusOrchestrator(hs)
            return self._tenant_orchestrators[tenant_id]

    # Backward-compatible default-tenant accessors
    @property
    def hybrid_service(self) -> HybridRetrievalService:
        return self.get_hybrid_service("default")

    @property
    def orchestrator(self) -> NexusOrchestrator:
        return self.get_orchestrator("default")

    def ingest_bytes_sync(self, tenant_id: str, content: bytes, filename: str) -> Dict[str, Any]:
        """Executes parsing, parent-child chunking, and incremental indexing for a tenant."""
        pages_data = self.parser.parse_document(content, filename)
        child_chunks, parent_map = self.chunker.process_document(pages_data, filename)
        res = self.get_hybrid_service(tenant_id).build_index(child_chunks, parent_map)
        return {
            "status": "success",
            "tenant_id": tenant_id,
            "filename": filename,
            "pages": len(pages_data),
            "child_chunks": len(child_chunks),
            "parent_sections": len(parent_map),
            "graph_triples": res.get("graph_triples", 0),
        }

    def submit_ingestion_job(self, tenant_id: str, content: bytes, filename: str) -> Dict[str, Any]:
        """Queues document ingestion onto the background worker pool and returns job metadata."""
        job_id = uuid.uuid4().hex[:12]
        now = datetime.now(timezone.utc).isoformat()
        record: Dict[str, Any] = {
            "job_id": job_id,
            "tenant_id": tenant_id,
            "filename": filename,
            "status": "queued",
            "created_at": now,
            "completed_at": None,
            "result": None,
            "error": None,
        }
        with self._lock:
            self._jobs[job_id] = record

        def _worker() -> None:
            with self._lock:
                self._jobs[job_id]["status"] = "processing"
            try:
                summary = self.ingest_bytes_sync(tenant_id, content, filename)
                with self._lock:
                    self._jobs[job_id]["status"] = "completed"
                    self._jobs[job_id]["result"] = summary
                    self._jobs[job_id]["completed_at"] = datetime.now(timezone.utc).isoformat()
            except Exception as exc:
                with self._lock:
                    self._jobs[job_id]["status"] = "failed"
                    self._jobs[job_id]["error"] = str(exc)
                    self._jobs[job_id]["completed_at"] = datetime.now(timezone.utc).isoformat()

        self._job_executor.submit(_worker)
        return dict(record)

    def get_job(self, job_id: str, tenant_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job or job.get("tenant_id") != tenant_id:
                return None
            return dict(job)

    def list_jobs(self, tenant_id: str) -> List[Dict[str, Any]]:
        with self._lock:
            return [dict(j) for j in self._jobs.values() if j.get("tenant_id") == tenant_id]

    def clear_all_tenants(self) -> None:
        with self._lock:
            for hs in self._tenant_hybrids.values():
                hs.clear()
            self._tenant_hybrids.clear()
            self._tenant_orchestrators.clear()
            self._jobs.clear()

    def warmup(self) -> None:
        """Initializes shared engines eagerly during FastAPI server startup."""
        _ = self.parser
        _ = self.chunker
        _ = self.vector_store
        _ = self.reranker
        _ = self.evaluator
        _ = self.get_hybrid_service("default")


_container: Optional[ServiceContainer] = None


def get_container() -> ServiceContainer:
    """Returns the global ServiceContainer singleton, creating it on first access."""
    global _container
    if _container is None:
        _container = ServiceContainer()
    return _container


def reset_container(
    persist_path: Optional[str] = None,
    tenant_data_dir: Optional[str] = None,
    persist_enabled: bool = True,
) -> ServiceContainer:
    """Resets the global ServiceContainer (primarily for test isolation)."""
    global _container
    if persist_path is not None and tenant_data_dir is None:
        tenant_data_dir = str(Path(persist_path).parent / "tenants")
    _container = ServiceContainer(tenant_data_dir=tenant_data_dir, persist_enabled=persist_enabled)
    return _container
