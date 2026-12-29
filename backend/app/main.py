"""
NexusRAG FastAPI Enterprise Application Gateway.
Provides asynchronous endpoints, SSE streaming, OpenAPI docs, and CORS middleware.
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.api.v1.router import api_router
from backend.app.core.config import settings
from backend.app.core.container import get_container
from backend.app.core.logging import logger


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup and shutdown hooks."""
    logger.info("Initializing NexusRAG Engine...")
    logger.info(f"Primary LLM: {settings.PRIMARY_LLM}, Embedding Model: {settings.EMBEDDING_MODEL}")
    logger.info(f"API Key Status: {settings.key_status()}")
    container = get_container()
    container.warmup()
    app.state.container = container
    yield
    logger.info("NexusRAG Engine shutting down.")


app = FastAPI(
    title=settings.PROJECT_NAME,
    description=(
        "Autonomous Deep-Research & Graph-RAG Engine with Layout-Aware Ingestion, "
        "AST-Validated Python Sandbox, and Multi-Agent Orchestration."
    ),
    version="2.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS Middleware (explicit origins when credentials are allowed)
allow_wildcard = "*" in settings.CORS_ORIGINS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=not allow_wildcard,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)

# Mount API v1 router
app.include_router(api_router, prefix=settings.API_V1_STR)


@app.get("/")
def root():
    return {
        "engine": settings.PROJECT_NAME,
        "version": "2.0.0",
        "documentation": "/docs",
        "health": f"{settings.API_V1_STR}/health",
        "status": "operational",
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.app.main:app", host="0.0.0.0", port=8000, reload=True)
