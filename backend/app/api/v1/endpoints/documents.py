"""
Document ingestion, layout-aware parsing, inspection, and indexing endpoints.
"""

from backend.app.core.container import ServiceContainer, get_container
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from pydantic import BaseModel

router = APIRouter()


class IngestionSummaryResponse(BaseModel):
    status: str
    filename: str
    pages: int
    child_chunks: int
    parent_sections: int
    graph_triples: int


@router.post("/upload", response_model=IngestionSummaryResponse)
async def upload_document(
    file: UploadFile = File(...),
    container: ServiceContainer = Depends(get_container),
):
    """Uploads and indexes a document through layout-aware parent-child chunking and GraphRAG."""
    filename = file.filename or "uploaded_document"
    try:
        content = await file.read()
        pages_data = container.parser.parse_document(content, filename)
        child_chunks, parent_map = container.chunker.process_document(pages_data, filename)
        res = container.hybrid_service.build_index(child_chunks, parent_map)

        return IngestionSummaryResponse(
            status="success",
            filename=filename,
            pages=len(pages_data),
            child_chunks=len(child_chunks),
            parent_sections=len(parent_map),
            graph_triples=res.get("graph_triples", 0),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {e}") from e


@router.get("/documents")
def list_documents(container: ServiceContainer = Depends(get_container)):
    """Lists indexed document chunks, parent sections, and knowledge graph stats."""
    hs = container.hybrid_service
    return {
        "total_child_chunks": len(hs.child_chunks),
        "total_parent_sections": len(hs.parent_sections),
        "knowledge_graph_nodes": hs.graph_store.graph.number_of_nodes(),
        "knowledge_graph_edges": hs.graph_store.graph.number_of_edges(),
    }


@router.get("/documents/inspect")
def inspect_documents(limit: int = 100, container: ServiceContainer = Depends(get_container)):
    """Returns sample child chunks and linked parent context sections for UI inspection."""
    hs = container.hybrid_service
    safe_limit = max(1, min(limit, 500))
    chunks = hs.child_chunks[:safe_limit]
    parent_ids = {c.get("parent_id") for c in chunks if c.get("parent_id")}
    parents = {pid: hs.parent_sections[pid] for pid in parent_ids if pid in hs.parent_sections}
    return {
        "total_child_chunks": len(hs.child_chunks),
        "total_parent_sections": len(hs.parent_sections),
        "child_chunks": chunks,
        "parent_sections": parents,
    }


@router.delete("/documents")
def clear_documents(container: ServiceContainer = Depends(get_container)):
    """Clears all indexed chunks, Qdrant vectors, BM25 index, graph entities, and persisted state."""
    container.hybrid_service.clear()
    return {"status": "cleared"}
