"""
Document ingestion (sync + async background jobs), layout-aware parsing, inspection, and indexing endpoints.
All operations are isolated by X-Tenant-ID.
"""

from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from backend.app.core.config import settings
from backend.app.core.container import ServiceContainer, get_container
from backend.app.core.security import validate_tenant_id

router = APIRouter()


class IngestionSummaryResponse(BaseModel):
    status: str
    tenant_id: str
    filename: str
    pages: int
    child_chunks: int
    parent_sections: int
    graph_triples: int


class AsyncJobResponse(BaseModel):
    job_id: str
    tenant_id: str
    filename: str
    status: str
    created_at: str
    completed_at: Optional[str] = None
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


@router.post("/upload", response_model=IngestionSummaryResponse)
async def upload_document(
    file: UploadFile = File(...),
    async_mode: bool = Query(default=False, description="Queue ingestion in background worker and return 202 job_id"),
    tenant_id: str = Depends(validate_tenant_id),
    container: ServiceContainer = Depends(get_container),
):
    """Uploads and indexes a document for the requested tenant (sync or background async job)."""
    filename = file.filename or "uploaded_document"
    content = await file.read()
    max_bytes = settings.MAX_UPLOAD_MB * 1024 * 1024
    if len(content) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds maximum allowed size of {settings.MAX_UPLOAD_MB} MB.",
        )

    if async_mode:
        job = container.submit_ingestion_job(tenant_id, content, filename)
        return JSONResponse(status_code=202, content=job)

    try:
        res = container.ingest_bytes_sync(tenant_id, content, filename)
        return IngestionSummaryResponse(**res)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {e}") from e


@router.get("/jobs")
def list_ingestion_jobs(
    tenant_id: str = Depends(validate_tenant_id),
    container: ServiceContainer = Depends(get_container),
):
    """Lists background ingestion jobs belonging to the active tenant."""
    return {"tenant_id": tenant_id, "jobs": container.list_jobs(tenant_id)}


@router.get("/jobs/{job_id}", response_model=AsyncJobResponse)
def get_ingestion_job(
    job_id: str,
    tenant_id: str = Depends(validate_tenant_id),
    container: ServiceContainer = Depends(get_container),
):
    """Polls status and summary of a tenant's background ingestion job."""
    job = container.get_job(job_id, tenant_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found for tenant '{tenant_id}'.")
    return AsyncJobResponse(**job)


@router.get("/documents")
def list_documents(
    tenant_id: str = Depends(validate_tenant_id),
    container: ServiceContainer = Depends(get_container),
):
    """Lists indexed document chunks, parent sections, and knowledge graph stats for the tenant."""
    hs = container.get_hybrid_service(tenant_id)
    return {
        "tenant_id": tenant_id,
        "total_child_chunks": len(hs.child_chunks),
        "total_parent_sections": len(hs.parent_sections),
        "knowledge_graph_nodes": hs.graph_store.graph.number_of_nodes(),
        "knowledge_graph_edges": hs.graph_store.graph.number_of_edges(),
    }


@router.get("/documents/inspect")
def inspect_documents(
    limit: int = 100,
    tenant_id: str = Depends(validate_tenant_id),
    container: ServiceContainer = Depends(get_container),
):
    """Returns sample child chunks and linked parent context sections for the tenant."""
    hs = container.get_hybrid_service(tenant_id)
    safe_limit = max(1, min(limit, 500))
    chunks = hs.child_chunks[:safe_limit]
    parent_ids = {c.get("parent_id") for c in chunks if c.get("parent_id")}
    parents = {pid: hs.parent_sections[pid] for pid in parent_ids if pid in hs.parent_sections}
    return {
        "tenant_id": tenant_id,
        "total_child_chunks": len(hs.child_chunks),
        "total_parent_sections": len(hs.parent_sections),
        "child_chunks": chunks,
        "parent_sections": parents,
    }


@router.delete("/documents")
def clear_documents(
    tenant_id: str = Depends(validate_tenant_id),
    container: ServiceContainer = Depends(get_container),
):
    """Clears only the requesting tenant's indexed chunks, vectors, BM25, graph, and disk state."""
    container.get_hybrid_service(tenant_id).clear()
    return {"status": "cleared", "tenant_id": tenant_id}
