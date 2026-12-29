"""
Knowledge Graph visualization endpoints (tenant-isolated).
"""

from fastapi import APIRouter, Depends

from backend.app.core.container import ServiceContainer, get_container
from backend.app.core.security import validate_tenant_id

router = APIRouter()


@router.get("/visualize")
def get_graph_data(
    limit: int = 80,
    tenant_id: str = Depends(validate_tenant_id),
    container: ServiceContainer = Depends(get_container),
):
    """Returns nodes and edges for Cytoscape / D3 graph rendering for the requesting tenant."""
    return container.get_hybrid_service(tenant_id).graph_store.get_visualization_data(max_nodes=limit)
