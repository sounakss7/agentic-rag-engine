"""
Security, multi-tenant validation, optional API key authentication, and sliding-window rate limiting.
"""

import hmac
import re
import threading
import time
from collections import defaultdict, deque
from typing import Deque, Dict, Optional

from fastapi import Depends, Header, HTTPException, Request

from backend.app.core.config import settings

_TENANT_PATTERN = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")


def validate_tenant_id(
    x_tenant_id: Optional[str] = Header(default="default", alias="X-Tenant-ID"),
) -> str:
    """Validates and normalizes the tenant namespace header to prevent path traversal."""
    tenant = (x_tenant_id or "default").strip()
    if not _TENANT_PATTERN.match(tenant):
        raise HTTPException(
            status_code=400,
            detail="Invalid X-Tenant-ID. Use 1-64 alphanumeric, '-' or '_' characters.",
        )
    return tenant


def require_api_auth(
    authorization: Optional[str] = Header(default=None),
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
) -> None:
    """Enforces constant-time Bearer or X-API-Key authentication when API_AUTH_TOKEN is configured."""
    expected = settings.active_auth_token
    if not expected:
        return

    provided = x_api_key
    if not provided and authorization and authorization.lower().startswith("bearer "):
        provided = authorization[7:].strip()

    if not provided or not hmac.compare_digest(provided, expected):
        raise HTTPException(
            status_code=401,
            detail="Unauthorized: valid Bearer token or X-API-Key header required.",
            headers={"WWW-Authenticate": "Bearer"},
        )


class SlidingWindowRateLimiter:
    """Thread-safe 60-second sliding-window rate limiter keyed by client IP and tenant."""

    def __init__(self) -> None:
        self._hits: Dict[str, Deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()

    def check(self, key: str, limit_per_minute: int) -> None:
        if limit_per_minute <= 0:
            return
        now = time.monotonic()
        cutoff = now - 60.0
        with self._lock:
            bucket = self._hits[key]
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= limit_per_minute:
                retry_after = max(1, int(60.0 - (now - bucket[0])) + 1)
                raise HTTPException(
                    status_code=429,
                    detail=f"Rate limit exceeded ({limit_per_minute} requests/minute).",
                    headers={"Retry-After": str(retry_after)},
                )
            bucket.append(now)


rate_limiter = SlidingWindowRateLimiter()


def enforce_rate_limit(
    request: Request,
    tenant_id: str = Depends(validate_tenant_id),
) -> None:
    """FastAPI dependency enforcing per-IP, per-tenant sliding-window rate limits."""
    client_host = request.client.host if request.client else "unknown"
    rate_limiter.check(f"{client_host}:{tenant_id}", settings.RATE_LIMIT_PER_MINUTE)
