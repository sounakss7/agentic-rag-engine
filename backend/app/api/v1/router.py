"""
NexusRAG API v1 Central Router.
Applies API key authentication and sliding-window rate limiting to operational endpoints
while keeping health diagnostics publicly reachable for container probes.
"""

from fastapi import APIRouter, Depends

from backend.app.api.v1.endpoints import chat, documents, evaluate, graph, health
from backend.app.core.security import enforce_rate_limit, require_api_auth

api_router = APIRouter()

_protected = [Depends(require_api_auth), Depends(enforce_rate_limit)]

api_router.include_router(health.router, tags=["Health & Diagnostics"])
api_router.include_router(documents.router, tags=["Documents & Ingestion"], dependencies=_protected)
api_router.include_router(graph.router, tags=["Knowledge Graph"], dependencies=_protected)
api_router.include_router(chat.router, tags=["Multi-Agent Research Chat"], dependencies=_protected)
api_router.include_router(evaluate.router, tags=["Evaluation & Benchmarking"], dependencies=_protected)
