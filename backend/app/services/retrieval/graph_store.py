"""
NexusRAG Knowledge Graph (GraphRAG) Store.
Extracts entity-relation-entity triples from parent sections and performs 1-hop & 2-hop
subgraph traversal for relational queries, with JSON serialization support.
"""

import json
import re
from collections import deque
from typing import Any, Dict, List, Tuple

import networkx as nx
from pydantic import BaseModel, Field

from backend.app.core.config import settings
from backend.app.core.llm import genai_types, generate_content_with_cascade, strip_json_fences
from backend.app.core.logging import logger

_STOP_WORDS = frozenset({
    "what", "when", "where", "which", "whom", "whose", "why", "how",
    "with", "from", "that", "this", "these", "those", "about", "into",
    "have", "has", "had", "were", "was", "are", "been", "being",
    "does", "did", "will", "would", "could", "should", "their", "there",
    "they", "them", "then", "than", "only", "also", "some", "such",
    "more", "most", "very", "tell", "give", "show", "find", "explain",
    "describe", "between", "among", "during", "after", "before", "under",
})


class GraphTriple(BaseModel):
    subject: str = Field(description="Subject entity, e.g. Apple Inc, Revenue, Q3 2024")
    predicate: str = Field(description="Relationship or verb, e.g. REPORTED_REVENUE, INCREASED_BY, LOCATED_IN")
    object: str = Field(description="Object entity or value, e.g. $89.5 Billion, 14%, California")


class ExtractedTriplesList(BaseModel):
    triples: List[GraphTriple] = Field(default_factory=list)


class GraphStoreService:
    """
    Knowledge Graph (GraphRAG) management engine.
    Constructs a MultiDiGraph of entities, attributes, and relationships
    and supports 1-hop and 2-hop associative subgraph traversal.
    """

    def __init__(self):
        self.graph = nx.MultiDiGraph()

    def clear(self) -> None:
        """Resets the knowledge graph."""
        self.graph.clear()

    def build_graph_from_sections(self, parent_sections: Dict[str, Dict[str, Any]]) -> int:
        """Extracts entity-relation triples from parent sections and indexes them into the graph."""
        total_triples = 0

        for parent_id, sec_data in parent_sections.items():
            content = sec_data.get("content", "")
            source = sec_data.get("metadata", {}).get("source", "doc")
            page = sec_data.get("metadata", {}).get("page", 1)

            if not content or len(content.strip()) < 30:
                continue

            extracted_triples: List[Tuple[str, str, str]] = []

            # 1. LLM-Assisted Triple Extraction via shared cascade
            cfg = (
                genai_types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=ExtractedTriplesList,
                )
                if genai_types
                else None
            )
            prompt = (
                "Extract the key factual relationships, financial metrics, and entities from this text "
                "into clean (subject, predicate, object) triples.\n\n"
                f"Text:\n{content[:1500]}\n\n"
                "Extract up to 6 high-value triples."
            )
            raw_text = generate_content_with_cascade(
                prompt, config=cfg, context_label=f"GraphExtractor({parent_id})"
            )
            if raw_text:
                try:
                    parsed = json.loads(strip_json_fences(raw_text))
                    for item in parsed.get("triples", []):
                        s = str(item.get("subject", "")).strip()
                        p = str(item.get("predicate", "")).strip().upper().replace(" ", "_")
                        o = str(item.get("object", "")).strip()
                        if s and p and o and len(s) < 100 and len(o) < 120:
                            extracted_triples.append((s, p, o))
                except Exception as e:
                    logger.debug(f"Graph JSON parse notice on {parent_id}: {e}")

            # 2. Rule-Based Fallback Extraction
            if not extracted_triples:
                extracted_triples = self._extract_heuristic_triples(content)

            for s, p, o in extracted_triples:
                self.graph.add_node(s, label=s, type="entity")
                self.graph.add_node(o, label=o, type="value_or_entity")
                self.graph.add_edge(s, o, relation=p, source=source, page=page, parent_id=parent_id)
                total_triples += 1

        logger.info(
            f"Knowledge Graph updated: {self.graph.number_of_nodes()} nodes, "
            f"{self.graph.number_of_edges()} edges."
        )
        return total_triples

    @staticmethod
    def _extract_heuristic_triples(text: str) -> List[Tuple[str, str, str]]:
        """Fast regex extraction for structured attributes, metrics, and corporate relations."""
        triples: List[Tuple[str, str, str]] = []
        for raw_line in text.splitlines():
            line = raw_line.strip().lstrip("-* ").strip()
            if ":" in line and not line.startswith("http") and not line.startswith("|"):
                k, v = line.split(":", 1)
                k, v = k.strip(), v.strip()
                if 2 < len(k) < 50 and 1 < len(v) < 100:
                    triples.append((k, "HAS_VALUE", v))

            rel_match = re.search(
                r"^([A-Z][A-Za-z0-9\.\s&]{2,45}?)\s+(owns|operates|acquired|partnered with)\s+(?:the\s+)?([A-Z][A-Za-z0-9\.\s,&\-]{2,55})",
                line,
            )
            if rel_match:
                s, p, o = rel_match.groups()
                o = re.split(r"\s+(?:in|for|maturing|\()\b", o, maxsplit=1)[0].strip(" .,")
                if s and o:
                    triples.append((s.strip(), p.strip().upper().replace(" ", "_"), o))

            loc_match = re.search(
                r"^([A-Z][A-Za-z0-9\.\s&]{2,45}?)\s+maintains\s+.*?\bin\s+([A-Z][A-Za-z\s,]{2,45})",
                line,
            )
            if loc_match:
                s, o = loc_match.groups()
                triples.append((s.strip(), "OPERATES_IN", o.strip(" .,")))

            bank_match = re.search(
                r"^([A-Z][A-Za-z0-9\.\s&]{2,45}?)\s+holds\s+.*?\bwith\s+([A-Z][A-Za-z0-9\.\s&]{2,45})",
                line,
            )
            if bank_match:
                s, o = bank_match.groups()
                o = re.split(r"\s+(?:maturing|in|for)\b", o, maxsplit=1)[0].strip(" .,")
                if s and o:
                    triples.append((s.strip(), "HOLDS_FACILITY_WITH", o))

            num_match = re.search(
                r"([A-Za-z\s]{3,30})\s+(increased by|decreased by|reached|totaled|reported)\s+([\$€£]?\d+[\d\.,]*%?|[A-Za-z0-9\.\-\s]{2,40})",
                line,
                re.IGNORECASE,
            )
            if num_match:
                s, p, o = num_match.groups()
                triples.append((s.strip(), p.strip().upper().replace(" ", "_"), o.strip()))

        return triples[:10]

    def search_subgraph(
        self,
        query: str,
        top_k: int = settings.TOP_K_GRAPH,
        max_hops: int = 2,
    ) -> List[Dict[str, Any]]:
        """
        Discovers seed entities matching non-stopword query terms and traverses
        1-hop and 2-hop neighborhoods via BFS.
        """
        if self.graph.number_of_edges() == 0:
            return []

        raw_terms = re.findall(r"\b[A-Za-z0-9_]{3,}\b", query.lower())
        query_terms = {t for t in raw_terms if t not in _STOP_WORDS}
        if not query_terms:
            query_terms = set(raw_terms)
        if not query_terms:
            return []

        # Score seed nodes by number of matching query terms
        scored_seeds: List[Tuple[int, Any]] = []
        for node in self.graph.nodes():
            node_str = str(node).lower()
            hits = sum(1 for term in query_terms if term in node_str)
            if hits > 0:
                scored_seeds.append((hits, node))

        if not scored_seeds:
            for u, v, data in self.graph.edges(data=True):
                rel = str(data.get("relation", "")).lower()
                if any(term in rel for term in query_terms):
                    scored_seeds.append((1, u))
                    scored_seeds.append((1, v))

        scored_seeds.sort(key=lambda x: x[0], reverse=True)
        seed_nodes = []
        seen_seed = set()
        for _, node in scored_seeds:
            if node not in seen_seed:
                seen_seed.add(node)
                seed_nodes.append(node)
            if len(seed_nodes) >= 6:
                break

        if not seed_nodes:
            return []

        results: List[Dict[str, Any]] = []
        seen_edges = set()
        visited_nodes = set(seed_nodes)
        queue = deque([(node, 1) for node in seed_nodes])

        while queue and len(results) < top_k:
            node, hop = queue.popleft()
            if hop > max_hops:
                continue

            hop_score = 0.88 if hop == 1 else 0.72

            for _, target, data in self.graph.out_edges(node, data=True):
                rel = data.get("relation", "RELATED_TO")
                edge_id = (str(node), str(target), rel)
                if edge_id not in seen_edges:
                    seen_edges.add(edge_id)
                    results.append(self._format_edge_hit(node, rel, target, data, hop, hop_score, len(results)))
                    if len(results) >= top_k:
                        break
                if hop < max_hops and target not in visited_nodes:
                    visited_nodes.add(target)
                    queue.append((target, hop + 1))

            if len(results) >= top_k:
                break

            for source, _, data in self.graph.in_edges(node, data=True):
                rel = data.get("relation", "RELATED_TO")
                edge_id = (str(source), str(node), rel)
                if edge_id not in seen_edges:
                    seen_edges.add(edge_id)
                    results.append(self._format_edge_hit(source, rel, node, data, hop, hop_score - 0.02, len(results)))
                    if len(results) >= top_k:
                        break
                if hop < max_hops and source not in visited_nodes:
                    visited_nodes.add(source)
                    queue.append((source, hop + 1))

        return results[:top_k]

    @staticmethod
    def _format_edge_hit(
        subject: Any,
        relation: str,
        obj: Any,
        data: Dict[str, Any],
        hop: int,
        score: float,
        idx: int,
    ) -> Dict[str, Any]:
        fact_str = f"({subject}) --[{relation}]--> ({obj})"
        return {
            "chunk_id": f"graph_edge_{idx}",
            "content": f"[Knowledge Graph {hop}-hop Relation] {fact_str}",
            "parent_id": data.get("parent_id", ""),
            "metadata": {
                "source": f"Knowledge Graph: {data.get('source', 'graph')}",
                "page": data.get("page", 1),
                "subject": str(subject),
                "relation": relation,
                "object": str(obj),
                "hop": hop,
                "is_graph": True,
            },
            "score": round(score, 2),
            "search_type": "knowledge_graph",
        }

    def get_visualization_data(self, max_nodes: int = 60) -> Dict[str, Any]:
        """Exports nodes and edges in D3 / Cytoscape JSON format for frontend rendering."""
        nodes = []
        edges = []

        subgraph_nodes = list(self.graph.nodes())[:max_nodes]
        sub = self.graph.subgraph(subgraph_nodes)

        for n in sub.nodes(data=True):
            node_id = str(n[0])
            nodes.append({
                "id": node_id,
                "label": node_id[:25],
                "title": node_id,
                "group": n[1].get("type", "entity"),
            })

        for u, v, data in sub.edges(data=True):
            edges.append({
                "from": str(u),
                "to": str(v),
                "label": str(data.get("relation", "RELATED_TO"))[:20],
                "title": f"{u} -> {data.get('relation')} -> {v}",
            })

        return {
            "nodes": nodes,
            "edges": edges,
            "total_nodes": self.graph.number_of_nodes(),
            "total_edges": self.graph.number_of_edges(),
        }

    def to_dict(self) -> Dict[str, Any]:
        """Serializes graph nodes and edges to JSON-safe dict."""
        return {
            "nodes": [
                {"id": str(n), "label": data.get("label", str(n)), "type": data.get("type", "entity")}
                for n, data in self.graph.nodes(data=True)
            ],
            "edges": [
                {
                    "source_node": str(u),
                    "target_node": str(v),
                    "relation": data.get("relation", "RELATED_TO"),
                    "source": data.get("source", "doc"),
                    "page": data.get("page", 1),
                    "parent_id": data.get("parent_id", ""),
                }
                for u, v, data in self.graph.edges(data=True)
            ],
        }

    def from_dict(self, payload: Dict[str, Any]) -> None:
        """Restores graph state from serialized dict."""
        self.clear()
        for n in payload.get("nodes", []):
            self.graph.add_node(n["id"], label=n.get("label", n["id"]), type=n.get("type", "entity"))
        for e in payload.get("edges", []):
            self.graph.add_edge(
                e["source_node"],
                e["target_node"],
                relation=e.get("relation", "RELATED_TO"),
                source=e.get("source", "doc"),
                page=e.get("page", 1),
                parent_id=e.get("parent_id", ""),
            )
