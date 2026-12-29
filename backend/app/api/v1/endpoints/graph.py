"""
Knowledge Graph visualization endpoints.
"""

from backend.app.core.container import ServiceContainer, get_container
from fastapi import APIRouter, Depends

router = APIRouter()


@router.get("/visualize")
def get_graph_data(limit: int = 80, container: ServiceContainer = Depends(get_container)):
    """Returns nodes and edges for Cytoscape / D3 graph rendering."""
    return container.hybrid_service.graph_store.get_visualization_data(max_nodes=limit)
