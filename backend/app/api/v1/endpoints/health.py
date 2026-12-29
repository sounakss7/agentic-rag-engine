"""
Health check and telemetry endpoint.
"""

from fastapi import APIRouter

from backend.app.core.config import get_degraded_status, settings

router = APIRouter()


@router.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": settings.PROJECT_NAME,
        "key_status": settings.key_status(),
        "auth_enabled": bool(settings.active_auth_token),
        "rate_limit_per_minute": settings.RATE_LIMIT_PER_MINUTE,
        "degraded_components": get_degraded_status(),
    }
