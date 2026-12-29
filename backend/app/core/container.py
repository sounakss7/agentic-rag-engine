"""
Lazy-loaded application service container for NexusRAG.
Prevents heavy network/model initialization at module import time while supporting FastAPI lifespan warmup.
"""

from typing import Optional

from backend.app.core.config import settings
from backend.app.services.agents.orchestrator import NexusOrchestrator
from backend.app.services.evaluation.evaluator import NexusEvaluator
from backend.app.services.ingestion.chunker import HierarchicalChunker
from backend.app.services.ingestion.parser import LayoutAwareParser
from backend.app.services.retrieval.hybrid import HybridRetrievalService


class ServiceContainer:
    """Holds shared backend service singletons initialized lazily or via lifespan."""

    def __init__(self, persist_path: Optional[str] = None) -> None:
        self._persist_path = settings.INDEX_STATE_PATH if persist_path is None else persist_path
        self._parser: Optional[LayoutAwareParser] = None
        self._chunker: Optional[HierarchicalChunker] = None
        self._hybrid_service: Optional[HybridRetrievalService] = None
        self._orchestrator: Optional[NexusOrchestrator] = None
        self._evaluator: Optional[NexusEvaluator] = None

    @property
    def parser(self) -> LayoutAwareParser:
        if self._parser is None:
            self._parser = LayoutAwareParser()
        return self._parser

    @property
    def chunker(self) -> HierarchicalChunker:
        if self._chunker is None:
            self._chunker = HierarchicalChunker()
        return self._chunker

    @property
    def hybrid_service(self) -> HybridRetrievalService:
        if self._hybrid_service is None:
            self._hybrid_service = HybridRetrievalService(persist_path=self._persist_path)
        return self._hybrid_service

    @property
    def orchestrator(self) -> NexusOrchestrator:
        if self._orchestrator is None:
            self._orchestrator = NexusOrchestrator(self.hybrid_service)
        return self._orchestrator

    @property
    def evaluator(self) -> NexusEvaluator:
        if self._evaluator is None:
            self._evaluator = NexusEvaluator()
        return self._evaluator

    def warmup(self) -> None:
        """Initializes all core services eagerly during FastAPI server startup."""
        _ = self.parser
        _ = self.chunker
        _ = self.hybrid_service
        _ = self.orchestrator
        _ = self.evaluator


_container: Optional[ServiceContainer] = None


def get_container() -> ServiceContainer:
    """Returns the global ServiceContainer singleton, creating it on first access."""
    global _container
    if _container is None:
        _container = ServiceContainer()
    return _container


def reset_container(persist_path: Optional[str] = None) -> ServiceContainer:
    """Resets the global ServiceContainer (primarily for test isolation)."""
    global _container
    _container = ServiceContainer(persist_path=persist_path)
    return _container
