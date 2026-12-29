"""
NexusRAG Vector Store Client.
Connects to Qdrant Cloud with batched embeddings or runs an in-memory Cosine Similarity store.
Explicitly marks dense retrieval degraded if embeddings are unavailable instead of indexing random noise.
"""

import uuid
from typing import Any, Dict, List, Optional

import numpy as np

try:
    from qdrant_client import QdrantClient
    from qdrant_client.http.models import Distance, PointStruct, VectorParams
    IS_QDRANT_STUB = False
except ImportError:
    IS_QDRANT_STUB = True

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

        def recreate_collection(self, collection_name, vectors_config):
            self.store = {}
            return True

        def delete_collection(self, collection_name):
            self.store = {}
            return True

        def upsert(self, collection_name, points):
            for p in points:
                self.store[str(p.id)] = p
            return True

        def query_points(self, collection_name, query, limit=10):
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
                if hasattr(p, "vector") and p.vector is not None:
                    p_vec = np.array(p.vector, dtype=float)
                    p_norm = np.linalg.norm(p_vec)
                    cos = float(np.dot(q_vec, p_vec) / (q_norm * p_norm)) if (q_norm > 0 and p_norm > 0) else 0.0
                else:
                    cos = 0.0
                scored.append(Match(p.payload, cos))

            scored.sort(key=lambda x: x.score, reverse=True)
            return Res(scored[:limit])

from backend.app.core.config import clear_degraded, register_degraded, settings
from backend.app.core.llm import genai_types, get_genai_client
from backend.app.core.logging import logger


class VectorStoreService:
    """Manages dense vector indexing and similarity search in Qdrant Cloud or local memory."""

    def __init__(self):
        self.qdrant_client = self._init_qdrant()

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
                return client
            except Exception as e:
                logger.warning(f"Qdrant Cloud connection failed: {e}. Falling back to in-memory store.")

        register_degraded("Qdrant Vector DB", "Running in-memory Cosine store")
        return QdrantClient(":memory:")

    def ensure_collection(self) -> None:
        """Creates the Qdrant collection only if it does not already exist."""
        try:
            existing = {c.name for c in self.qdrant_client.get_collections().collections}
            if settings.QDRANT_COLLECTION not in existing:
                self.qdrant_client.create_collection(
                    collection_name=settings.QDRANT_COLLECTION,
                    vectors_config=VectorParams(size=settings.EMBEDDING_DIM, distance=Distance.COSINE),
                )
        except Exception as e:
            logger.warning(f"Qdrant ensure_collection notice: {e}")

    def clear_collection(self) -> None:
        """Deletes and recreates the Qdrant collection to wipe all stored vectors."""
        try:
            self.qdrant_client.delete_collection(collection_name=settings.QDRANT_COLLECTION)
        except Exception:
            pass
        try:
            self.qdrant_client.create_collection(
                collection_name=settings.QDRANT_COLLECTION,
                vectors_config=VectorParams(size=settings.EMBEDDING_DIM, distance=Distance.COSINE),
            )
        except Exception as e:
            logger.warning(f"Qdrant clear_collection notice: {e}")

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
    def _point_id(chunk_id: str) -> str:
        return str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk_id))

    def index_chunks(self, chunks: List[Dict[str, Any]]) -> int:
        """Incrementally upserts child chunks into Qdrant using deterministic UUID5 IDs."""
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
                id=self._point_id(chunk["chunk_id"]),
                vector=vec,
                payload={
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

        logger.info(f"Upserted {len(points)} vector chunks into Qdrant.")
        return len(points)

    def search(self, query: str, top_k: int = settings.TOP_K_VECTOR) -> List[Dict[str, Any]]:
        """Dense similarity search; returns [] when embeddings are unavailable."""
        q_vec = self.get_embedding(query)
        if q_vec is None:
            return []

        results = []
        try:
            res = self.qdrant_client.query_points(
                collection_name=settings.QDRANT_COLLECTION,
                query=q_vec,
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
            logger.warning(f"Vector search failed: {e}")

        return results
