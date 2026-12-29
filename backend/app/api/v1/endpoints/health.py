"""
Health check and telemetry endpoint.
"""

from backend.app.core.config import get_degraded_status, settings
from fastapi import APIRouter

router = APIRouter()

@router.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": settings.PROJECT_NAME,
        "key_status": settings.key_status(),
        "degraded_components": get_degraded_status()
    }
