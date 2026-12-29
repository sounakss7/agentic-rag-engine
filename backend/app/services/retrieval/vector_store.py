"""
NexusRAG Vector Store Client.
Connects to Qdrant Cloud with tenant-isolated payload filtering or runs an in-memory Cosine Similarity store.
Explicitly marks dense retrieval degraded if embeddings are unavailable instead of indexing random noise.
"""

import uuid
from typing import Any, Dict, List, Optional

import numpy as np

try:
    from qdrant_client import QdrantClient
    from qdrant_client.http.models import (
        Distance,
        FieldCondition,
        Filter,
        FilterSelector,
        MatchValue,
        PayloadSchemaType,
        PointStruct,
        VectorParams,
    )
    IS_QDRANT_STUB = False
except ImportError:
    IS_QDRANT_STUB = True

    class PayloadSchemaType:
        KEYWORD = "keyword"

    class MatchValue:
        def __init__(self, value=None):
            self.value = value

    class FieldCondition:
        def __init__(self, key=None, match=None):
            self.key = key
            self.match = match

    class Filter:
        def __init__(self, must=None):
            self.must = must or []

    class FilterSelector:
        def __init__(self, filter=None):
            self.filter = filter

    class VectorParams:
        def __init__(self, size=768, distance=None):
            self.size = size
            self.distance = distance

    class PointStruct:
        def __init__(self, id=None, vector=None, payload=None):
            self.id = id
            self.vector = vector
            self.payload = payload

    class Distance:
        COSINE = "COSINE"

    class QdrantClient:
        def __init__(self, *args, **kwargs):
            self.store: Dict[str, PointStruct] = {}

        def get_collections(self):
            class Col:
                name = settings.QDRANT_COLLECTION
            class Cols:
                collections = [Col()]
            return Cols()

        def create_collection(self, collection_name, vectors_config):
            return True

        def create_payload_index(self, collection_name, field_name, field_schema):
            return True

        def delete_collection(self, collection_name):
            self.store = {}
            return True

        def delete(self, collection_name, points_selector):
            filt = getattr(points_selector, "filter", None)
            if not filt or not getattr(filt, "must", None):
                self.store = {}
                return True
            to_delete = [
                pid for pid, p in self.store.items()
                if self._matches_filter(p.payload or {}, filt)
            ]
            for pid in to_delete:
                self.store.pop(pid, None)
            return True

        def upsert(self, collection_name, points):
            for p in points:
                self.store[str(p.id)] = p
            return True

        @staticmethod
        def _matches_filter(payload: Dict[str, Any], query_filter: Optional[Filter]) -> bool:
            if not query_filter or not getattr(query_filter, "must", None):
                return True
            for cond in query_filter.must:
                val = payload.get(cond.key)
                expected = getattr(cond.match, "value", None)
                if val != expected:
                    return False
            return True

        def query_points(self, collection_name, query, query_filter=None, limit=10):
            class Match:
                def __init__(self, payload, score):
                    self.payload = payload
                    self.score = score

            class Res:
                def __init__(self, points):
                    self.points = points
                def __iter__(self):
                    return iter(self.points)
                def __len__(self):
                    return len(self.points)
                def __getitem__(self, idx):
                    return self.points[idx]

            if not self.store or query is None:
                return Res([])

            q_vec = np.array(query, dtype=float)
            q_norm = np.linalg.norm(q_vec)
            scored = []

            for p in self.store.values():
                payload = p.payload or {}
                if not self._matches_filter(payload, query_filter):
                    continue
                if hasattr(p, "vector") and p.vector is not None:
                    p_vec = np.array(p.vector, dtype=float)
                    p_norm = np.linalg.norm(p_vec)
                    cos = float(np.dot(q_vec, p_vec) / (q_norm * p_norm)) if (q_norm > 0 and p_norm > 0) else 0.0
                else:
                    cos = 0.0
                scored.append(Match(payload, cos))

            scored.sort(key=lambda x: x.score, reverse=True)
            return Res(scored[:limit])


from backend.app.core.config import clear_degraded, register_degraded, settings
from backend.app.core.llm import genai_types, get_genai_client
from backend.app.core.logging import logger


class VectorStoreService:
    """Manages tenant-isolated dense vector indexing and similarity search in Qdrant Cloud or memory."""

    def __init__(self):
        self._is_remote_qdrant = False
        self.qdrant_client = self._init_qdrant()
        self._tenant_index_verified = False

    def _init_qdrant(self) -> QdrantClient:
        """Initializes connection to Qdrant Cloud or local in-memory store."""
        if settings.active_qdrant_url and settings.active_qdrant_key and not IS_QDRANT_STUB:
            try:
                client = QdrantClient(
                    url=settings.active_qdrant_url,
                    api_key=settings.active_qdrant_key,
                    timeout=10.0,
                    check_compatibility=False,
                )
                client.get_collections()
                logger.info(f"Connected to Qdrant Cloud at {settings.active_qdrant_url}")
                clear_degraded("Qdrant Vector DB")
                self._is_remote_qdrant = True
                return client
            except Exception as e:
                logger.warning(f"Qdrant Cloud connection failed: {e}. Falling back to in-memory store.")

        self._is_remote_qdrant = False
        register_degraded("Qdrant Vector DB", "Running in-memory Cosine store")
        return QdrantClient(":memory:")

    @staticmethod
    def _tenant_filter(tenant_id: str) -> Filter:
        return Filter(must=[FieldCondition(key="tenant_id", match=MatchValue(value=tenant_id))])

    def ensure_collection(self) -> None:
        """Creates the Qdrant collection and ensures tenant_id keyword index exists."""
        try:
            existing = {c.name for c in self.qdrant_client.get_collections().collections}
            if settings.QDRANT_COLLECTION not in existing:
                self.qdrant_client.create_collection(
                    collection_name=settings.QDRANT_COLLECTION,
                    vectors_config=VectorParams(size=settings.EMBEDDING_DIM, distance=Distance.COSINE),
                )
            if self._is_remote_qdrant and not IS_QDRANT_STUB and not self._tenant_index_verified:
                try:
                    self.qdrant_client.create_payload_index(
                        collection_name=settings.QDRANT_COLLECTION,
                        field_name="tenant_id",
                        field_schema=PayloadSchemaType.KEYWORD,
                    )
                    self._tenant_index_verified = True
                except Exception:
                    pass
        except Exception as e:
            logger.warning(f"Qdrant ensure_collection notice: {e}")

    def clear_collection(self, tenant_id: Optional[str] = None) -> None:
        """Clears only the given tenant's vectors when tenant_id is specified, or wipes the collection."""
        if tenant_id:
            try:
                self.qdrant_client.delete(
                    collection_name=settings.QDRANT_COLLECTION,
                    points_selector=FilterSelector(filter=self._tenant_filter(tenant_id)),
                )
                return
            except Exception as e:
                logger.debug(f"Tenant-scoped Qdrant delete notice ({tenant_id}): {e}")

        try:
            self.qdrant_client.delete_collection(collection_name=settings.QDRANT_COLLECTION)
            self._tenant_index_verified = False
        except Exception:
            pass
        self.ensure_collection()

    def get_embedding(self, text: str) -> Optional[List[float]]:
        """Generates 768-dimensional embedding vector via Gemini API, or returns None if unavailable."""
        client = get_genai_client()
        if not client:
            register_degraded("Gemini Embeddings", "Missing GEMINI_API_KEY; dense vector search disabled")
            return None

        try:
            emb_cfg = genai_types.EmbedContentConfig(output_dimensionality=settings.EMBEDDING_DIM) if genai_types else None
            res = client.models.embed_content(
                model=settings.EMBEDDING_MODEL,
                contents=text,
                config=emb_cfg,
            )
            if hasattr(res, "embedding") and hasattr(res.embedding, "values"):
                clear_degraded("Gemini Embeddings")
                return list(res.embedding.values)
            if hasattr(res, "embeddings") and res.embeddings:
                clear_degraded("Gemini Embeddings")
                return list(res.embeddings[0].values)
        except Exception as e:
            logger.warning(f"Gemini embedding API error: {e}")
            register_degraded("Gemini Embeddings", f"Embedding API failed: {e}")

        return None

    def get_embeddings_batch(self, texts: List[str]) -> List[Optional[List[float]]]:
        """Batch generation of embeddings; never fabricates random vectors on API failure."""
        if not texts:
            return []

        client = get_genai_client()
        if not client:
            register_degraded("Gemini Embeddings", "Missing GEMINI_API_KEY; dense vector search disabled")
            return [None] * len(texts)

        batch_size = 32
        emb_cfg = genai_types.EmbedContentConfig(output_dimensionality=settings.EMBEDDING_DIM) if genai_types else None
        results: List[Optional[List[float]]] = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            try:
                res = client.models.embed_content(
                    model=settings.EMBEDDING_MODEL,
                    contents=batch,
                    config=emb_cfg,
                )
                batch_embs: List[Optional[List[float]]] = []
                if hasattr(res, "embeddings") and res.embeddings:
                    batch_embs = [list(item.values) for item in res.embeddings]
                elif hasattr(res, "embedding") and hasattr(res.embedding, "values"):
                    batch_embs = [list(res.embedding.values)]

                if len(batch_embs) == len(batch):
                    clear_degraded("Gemini Embeddings")
                    results.extend(batch_embs)
                    continue
            except Exception as e:
                logger.warning(f"Batch embedding failed: {e}. Falling back to single calls.")

            for t in batch:
                results.append(self.get_embedding(t))

        return results

    @staticmethod
    def _point_id(chunk_id: str, tenant_id: str = "default") -> str:
        return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{tenant_id}::{chunk_id}"))

    def index_chunks(self, chunks: List[Dict[str, Any]], tenant_id: str = "default") -> int:
        """Incrementally upserts tenant-scoped child chunks into Qdrant."""
        if not chunks:
            return 0

        self.ensure_collection()
        texts = [c["content"] for c in chunks]
        embeddings = self.get_embeddings_batch(texts)

        points = []
        for idx, chunk in enumerate(chunks):
            vec = embeddings[idx] if idx < len(embeddings) else None
            if vec is None:
                continue
            points.append(PointStruct(
                id=self._point_id(chunk["chunk_id"], tenant_id=tenant_id),
                vector=vec,
                payload={
                    "tenant_id": tenant_id,
                    "chunk_id": chunk["chunk_id"],
                    "content": chunk["content"],
                    "parent_id": chunk.get("parent_id", ""),
                    "parent_content": chunk.get("parent_content", ""),
                    "metadata": chunk.get("metadata", {}),
                },
            ))

        if not points:
            logger.warning("[DEGRADED] No dense embeddings generated; skipped Qdrant vector upsert.")
            return 0

        batch_size = 64
        for i in range(0, len(points), batch_size):
            self.qdrant_client.upsert(
                collection_name=settings.QDRANT_COLLECTION,
                points=points[i:i + batch_size],
            )

        logger.info(f"Upserted {len(points)} vector chunks into Qdrant for tenant '{tenant_id}'.")
        return len(points)

    def search(
        self,
        query: str,
        top_k: int = settings.TOP_K_VECTOR,
        tenant_id: str = "default",
    ) -> List[Dict[str, Any]]:
        """Tenant-filtered dense similarity search; returns [] when embeddings are unavailable."""
        q_vec = self.get_embedding(query)
        if q_vec is None:
            return []

        results = []
        try:
            res = self.qdrant_client.query_points(
                collection_name=settings.QDRANT_COLLECTION,
                query=q_vec,
                query_filter=self._tenant_filter(tenant_id),
                limit=top_k,
            )
            pts = getattr(res, "points", res) or []

            for rank, pt in enumerate(pts):
                payload = getattr(pt, "payload", {}) or {}
                results.append({
                    "chunk_id": payload.get("chunk_id", f"chunk_{rank}"),
                    "content": payload.get("content", ""),
                    "parent_id": payload.get("parent_id", ""),
                    "parent_content": payload.get("parent_content", ""),
                    "metadata": payload.get("metadata", {}),
                    "score": float(getattr(pt, "score", 0.85)),
                    "rank": rank + 1,
                    "search_type": "dense_vector",
                })
        except Exception as e:
            logger.warning(f"Vector search failed for tenant '{tenant_id}': {e}")

        return results
