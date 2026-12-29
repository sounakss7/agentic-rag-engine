"""
NexusRAG Core Configuration & Secret Management.
Robust multi-tier configuration using Pydantic Settings and dynamic secret resolution.
"""

import os
from pathlib import Path
from typing import Dict, List, Optional

from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Load .env from repo root (if present) without overriding explicit environment variables
_REPO_ROOT = Path(__file__).resolve().parents[3]
load_dotenv(_REPO_ROOT / ".env", override=False)
load_dotenv(override=False)

# Track active degraded components
DEGRADED_REGISTRY: Dict[str, str] = {}


def register_degraded(component: str, reason: str = "") -> None:
    DEGRADED_REGISTRY[component] = reason


def clear_degraded(component: str) -> None:
    DEGRADED_REGISTRY.pop(component, None)


def get_degraded_status() -> Dict[str, str]:
    return dict(DEGRADED_REGISTRY)


class Settings(BaseSettings):
    """NexusRAG Global Enterprise Settings."""

    # Project metadata
    PROJECT_NAME: str = "NexusRAG - Autonomous Deep-Research & Graph-RAG Engine"
    API_V1_STR: str = "/api/v1"
    DEBUG: bool = False

    # LLM & Generation Models
    PRIMARY_LLM: str = "gemini-2.5-flash"
    CASCADE_MODELS: List[str] = Field(
        default_factory=lambda: ["gemini-2.5-flash", "gemini-3.5-flash-lite", "gemini-flash-latest"]
    )
    EMBEDDING_MODEL: str = "gemini-embedding-001"
    EMBEDDING_DIM: int = 768

    # API, Security & Persistence Settings
    CORS_ORIGINS: List[str] = Field(
        default_factory=lambda: ["http://localhost:8501", "http://127.0.0.1:8501"]
    )
    INDEX_STATE_PATH: str = "data/index_state.json"
    TENANT_DATA_DIR: str = "data/tenants"
    API_AUTH_TOKEN: Optional[str] = None
    RATE_LIMIT_PER_MINUTE: int = 60
    MAX_UPLOAD_MB: int = 25
    SANDBOX_TIMEOUT_SECONDS: int = 5

    # Chunking & Hierarchical Ingestion
    PARENT_CHUNK_SIZE: int = 1200
    CHILD_CHUNK_SIZE: int = 250
    CHUNK_OVERLAP: int = 40

    # Retrieval & Ranking Parameters
    QDRANT_COLLECTION: str = "nexus_knowledge_base"
    RRF_K: int = 60
    TOP_K_VECTOR: int = 10
    TOP_K_SPARSE: int = 10
    TOP_K_GRAPH: int = 8
    TOP_N_RERANK: int = 4
    FLASHRANK_MODEL: str = "ms-marco-TinyBERT-L-2-v2"
    RELEVANCE_THRESHOLD: float = 0.60

    # API Keys & Endpoints
    GEMINI_API_KEY: Optional[str] = None
    GOOGLE_API_KEY: Optional[str] = None
    QDRANT_URL: Optional[str] = None
    QDRANT_API_KEY: Optional[str] = None
    TAVILY_API_KEY: Optional[str] = None
    LANGCHAIN_API_KEY: Optional[str] = None

    model_config = SettingsConfigDict(case_sensitive=True, extra="allow")

    @property
    def active_gemini_key(self) -> Optional[str]:
        return self.GEMINI_API_KEY or self.GOOGLE_API_KEY or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")

    @property
    def active_qdrant_url(self) -> Optional[str]:
        return self.QDRANT_URL or os.getenv("QDRANT_URL")

    @property
    def active_qdrant_key(self) -> Optional[str]:
        return self.QDRANT_API_KEY or os.getenv("QDRANT_API_KEY")

    @property
    def active_tavily_key(self) -> Optional[str]:
        return self.TAVILY_API_KEY or os.getenv("TAVILY_API_KEY")

    @property
    def active_langchain_key(self) -> Optional[str]:
        return self.LANGCHAIN_API_KEY or os.getenv("LANGCHAIN_API_KEY")

    @property
    def active_auth_token(self) -> Optional[str]:
        return self.API_AUTH_TOKEN or os.getenv("API_AUTH_TOKEN")

    def key_status(self) -> Dict[str, bool]:
        return {
            "GEMINI_API_KEY": bool(self.active_gemini_key),
            "QDRANT_URL": bool(self.active_qdrant_url),
            "QDRANT_API_KEY": bool(self.active_qdrant_key),
            "TAVILY_API_KEY": bool(self.active_tavily_key),
            "LANGCHAIN_API_KEY": bool(self.active_langchain_key),
        }


# Global Singleton Settings Instance
settings = Settings()
