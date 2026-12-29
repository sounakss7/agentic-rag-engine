"""
NexusRAG Comprehensive Automated Verification Test Suite.
Runs offline with mocked external APIs (Gemini, Qdrant, Tavily) as well as real FastAPI integration tests.
"""

import ast
import io
import json
from pathlib import Path
from unittest.mock import MagicMock

import backend.app.core.container as container_mod
from backend.app.core.config import settings
from backend.app.main import app
from backend.app.services.agents.code_executor import CodeExecutionSandbox
from backend.app.services.agents.critic import CitationVerificationCritic
from backend.app.services.agents.orchestrator import NexusOrchestrator
from backend.app.services.ingestion.chunker import HierarchicalChunker
from backend.app.services.ingestion.parser import LayoutAwareParser
from backend.app.services.retrieval.graph_store import GraphStoreService
from backend.app.services.retrieval.hybrid import HybridRetrievalService
from backend.app.services.retrieval.vector_store import VectorStoreService
from evals.run_benchmark import run_benchmark
from fastapi.testclient import TestClient
from PIL import Image


def test_streamlit_ui_is_decoupled_from_backend_internals():
    """Verify app.py communicates via HTTP and does not import backend.* modules directly."""
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    tree = ast.parse(app_path.read_text(encoding="utf-8"))
    imported_modules = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_modules.append(node.module)
    assert not any(mod.startswith("backend") for mod in imported_modules)


def test_lazy_container_and_lifespan_warmup(tmp_path):
    """Verify ServiceContainer initializes lazily and warms up during FastAPI lifespan."""
    container_mod._container = None
    assert container_mod._container is None

    container_mod.reset_container(persist_path=str(tmp_path / "lifespan_state.json"))
    with TestClient(app) as client:
        assert hasattr(app.state, "container")
        res = client.get("/api/v1/health")
        assert res.status_code == 200
        assert res.json()["status"] == "healthy"


def test_layout_aware_table_and_image_parsing():
    """Verify CSV table extraction and transparent RGBA PNG flattening without crashes."""
    parser = LayoutAwareParser()
    csv_bytes = b"Quarter,Revenue,Growth\nQ1,$10.5B,12%\nQ2,$12.0B,15%\nQ3,$14.2B,18%\n"
    pages = parser.parse_document(csv_bytes, "financials.csv")

    assert len(pages) == 1
    assert "| Q1 | $10.5B | 12% |" in pages[0]["text"]
    assert len(pages[0]["tables"]) >= 1

    img = Image.new("RGBA", (64, 64), (255, 0, 0, 128))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    img_pages = parser.parse_document(buf.getvalue(), "transparent.png")
    assert len(img_pages) == 1
    assert "Image OCR parse failed" not in img_pages[0]["text"]


def test_parent_child_hierarchical_chunking():
    """Verify parent-child chunk linkage and preservation of parent blocks."""
    chunker = HierarchicalChunker(parent_chunk_size=400, child_chunk_size=100, chunk_overlap=20)
    pages_data = [{
        "page": 1,
        "text": (
            "NexusRAG is an enterprise research system that integrates Knowledge Graphs with vector search. "
            "It incorporates an autonomous planner that decomposes complex queries into parallel tasks. "
            "Furthermore, it includes a Python Code Interpreter sandbox to eliminate math hallucinations. "
            "This ensures 100 percent numerical precision across financial reports."
        ),
        "tables": [],
        "ocr_used": False,
        "source": "overview.txt",
    }]

    children, parent_map = chunker.process_document(pages_data, "overview.txt")
    assert len(children) >= 2
    assert len(parent_map) >= 1
    for child in children:
        p_id = child["parent_id"]
        assert p_id in parent_map
        assert child["content"] in parent_map[p_id]["content"]


def test_knowledge_graph_1hop_and_2hop_search():
    """Verify Knowledge Graph stop-word filtering and 1-hop + 2-hop traversal."""
    graph_store = GraphStoreService()
    graph_store.graph.add_edge("Apex Corp", "Vertex Holdings", relation="OWNS", source="filing.txt", page=1, parent_id="p1")
    graph_store.graph.add_edge(
        "Vertex Holdings", "Meridian Bank", relation="HOLDS_COVENANT_WITH", source="filing.txt", page=2, parent_id="p2"
    )
    graph_store.graph.add_edge("Unrelated Entity", "Other Value", relation="HAS_VALUE", source="other.txt", page=1, parent_id="p3")

    hits = graph_store.search_subgraph("What does Apex Corp own and connect to?", top_k=5, max_hops=2)
    contents = [h["content"] for h in hits]
    assert any("Vertex Holdings" in c and "1-hop" in c for c in contents)
    assert any("Meridian Bank" in c and "2-hop" in c for c in contents)
    assert not any("Unrelated Entity" in c for c in contents)


def test_python_code_interpreter_sandbox():
    """Verify deterministic pandas execution, AST/subprocess RCE blocking, and timeout enforcement."""
    sandbox = CodeExecutionSandbox()
    valid_code = (
        "import pandas as pd\n"
        "df = pd.DataFrame({'Revenue': [10.5, 12.0, 14.2]})\n"
        "diff = df['Revenue'].iloc[-1] - df['Revenue'].iloc[0]\n"
        "print(f'Revenue growth: ${diff:.2f} Billion')\n"
    )
    success, output = sandbox.execute_code(valid_code)
    assert success is True
    assert "Revenue growth: $3.70 Billion" in output

    for unsafe in [
        "import os\nos.system('echo pwned')",
        "open('secret.txt', 'w').write('x')",
        "eval('1 + 1')",
        "x = ().__class__.__bases__",
    ]:
        ok, msg = sandbox.execute_code(unsafe)
        assert ok is False
        assert "Security Policy Violation" in msg

    ok_timeout, msg_timeout = sandbox.execute_code("while True:\n    pass", timeout_seconds=1)
    assert ok_timeout is False
    assert "timed out" in msg_timeout.lower()


def test_incremental_indexing_and_clear(tmp_path):
    """Verify multi-document accumulation, persistence, and clean clear()."""
    state_file = tmp_path / "index_state.json"
    service = HybridRetrievalService(persist_path=str(state_file))
    chunker = HierarchicalChunker()

    c1, p1 = chunker.process_document(
        [{"page": 1, "text": "Alpha Robotics reported revenue of $120M in 2025.", "tables": [], "ocr_used": False, "source": "alpha.txt"}],
        "alpha.txt",
    )
    c2, p2 = chunker.process_document(
        [{"page": 1, "text": "Beta Semiconductor expanded fabrication capacity by 40%.", "tables": [], "ocr_used": False, "source": "beta.txt"}],
        "beta.txt",
    )

    service.build_index(c1, p1, append=True)
    service.build_index(c2, p2, append=True)
    assert len(service.child_chunks) == len(c1) + len(c2)
    assert state_file.exists()

    reloaded = HybridRetrievalService(persist_path=str(state_file))
    assert len(reloaded.sparse_search("Alpha Robotics revenue")) >= 1
    assert len(reloaded.sparse_search("Beta Semiconductor capacity")) >= 1

    reloaded.clear()
    assert len(reloaded.child_chunks) == 0
    assert reloaded.bm25 is None
    assert not state_file.exists()


def test_vector_store_no_random_hash_fallback(monkeypatch):
    """Verify VectorStoreService returns [] instead of random noise when Gemini key is absent."""
    monkeypatch.setattr(settings, "GEMINI_API_KEY", None)
    monkeypatch.setattr(settings, "GOOGLE_API_KEY", None)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    vs = VectorStoreService()
    assert vs.get_embedding("hello world") is None
    assert vs.index_chunks([{"chunk_id": "c1", "content": "Test content"}]) == 0
    assert vs.search("hello world") == []


def test_critic_citation_validation():
    """Verify programmatic citation index enforcement catches missing and out-of-range citations."""
    ok_missing, _ = CitationVerificationCritic.validate_citations("Revenue grew by 10%.", num_sources=2)
    assert ok_missing is False

    ok_oob, _ = CitationVerificationCritic.validate_citations("Revenue grew by 10% [99].", num_sources=2)
    assert ok_oob is False

    ok_valid, _ = CitationVerificationCritic.validate_citations("Revenue grew by 10% [1].", num_sources=2)
    assert ok_valid is True


def test_mocked_quantitative_code_sandbox_flow(monkeypatch):
    """Verify mocked Planner -> CodeSandbox subprocess -> Synthesizer end-to-end orchestration."""
    hybrid_service = HybridRetrievalService()
    pages = [{
        "page": 1,
        "text": "Quarterly Revenue: Q1 was 100 and Q2 was 150.",
        "tables": [],
        "ocr_used": False,
        "source": "q.txt",
    }]
    children, parents = HierarchicalChunker().process_document(pages, "q.txt")
    hybrid_service.build_index(children, parents)

    orchestrator = NexusOrchestrator(hybrid_service)
    monkeypatch.setattr(
        orchestrator.planner,
        "plan_query",
        lambda q, h: {
            "is_quantitative": True,
            "is_document_summary": False,
            "sub_tasks": [q],
            "hyde_expansion": q,
        },
    )
    monkeypatch.setattr(
        orchestrator.code_sandbox,
        "generate_calculation_code",
        lambda q, ctx: "print('Computed growth: 50.0%')",
    )
    monkeypatch.setattr(
        orchestrator.synthesizer,
        "synthesize_response",
        lambda **kwargs: (
            f"Growth is 50.0% based on sandbox ({kwargs.get('code_result')}) [1].",
            [{"citation_index": 1, "source": "q.txt", "page": 1, "snippet": "Q1 100 Q2 150", "url": ""}],
            0.95,
        ),
    )

    res = orchestrator.run("Calculate the percentage increase from 100 to 150.")
    assert res["code_execution_result"] == "Computed growth: 50.0%"
    assert "50.0%" in res["final_answer"]
    assert res["critic_passed"] is True


def test_mocked_corrective_web_fallback_and_critic_retry(monkeypatch):
    """Verify low-relevance local grading routes to Tavily web fallback and critic triggers refinement."""
    hybrid_service = HybridRetrievalService()
    children, parents = HierarchicalChunker().process_document(
        [{"page": 1, "text": "Unrelated gardening guide about tomatoes.", "tables": [], "ocr_used": False, "source": "garden.txt"}],
        "garden.txt",
    )
    hybrid_service.build_index(children, parents)

    orchestrator = NexusOrchestrator(hybrid_service)
    monkeypatch.setattr(
        orchestrator.planner,
        "plan_query",
        lambda q, h: {"is_quantitative": False, "is_document_summary": False, "sub_tasks": [q], "hyde_expansion": q},
    )
    monkeypatch.setattr(
        orchestrator.researchers,
        "execute_web_search",
        lambda q: [{
            "chunk_id": "web_1",
            "content": "Live web answer about Fusion Energy.",
            "parent_content": "Live web answer about Fusion Energy.",
            "metadata": {"source": "Web Grounding: https://example.com", "page": 1, "url": "https://example.com", "is_web": True},
            "relevance_score": 0.92,
        }],
    )

    synth_calls = {"count": 0}

    def fake_synth(**kwargs):
        synth_calls["count"] += 1
        if synth_calls["count"] == 1:
            return "Uncited draft answer.", [{"citation_index": 1, "source": "web", "page": 1, "snippet": "Fusion", "url": "https://example.com"}], 0.9
        return "Grounded web answer [1].", [{"citation_index": 1, "source": "web", "page": 1, "snippet": "Fusion", "url": "https://example.com"}], 0.9

    monkeypatch.setattr(orchestrator.synthesizer, "synthesize_response", fake_synth)

    review_mock = MagicMock(side_effect=[
        {"critic_passed": False, "critic_score": 0.4, "critic_feedback": "Missing citations"},
        {"critic_passed": True, "critic_score": 0.95, "critic_feedback": "Verified"},
    ])
    monkeypatch.setattr(orchestrator.critic, "review_answer", review_mock)

    res = orchestrator.run("What is the latest fusion energy milestone?")
    assert synth_calls["count"] == 2
    assert res["refinement_count"] == 2
    assert res["critic_passed"] is True
    assert "Tavily" in res["source_type"]
    assert "[1]" in res["final_answer"]


def test_fastapi_rest_evaluate_inspect_and_sse_endpoints(tmp_path):
    """Verify FastAPI REST, multi-doc /upload, /inspect, /evaluate, live SSE /chat/stream, and DELETE /documents."""
    container = container_mod.reset_container(persist_path=str(tmp_path / "api_state.json"))
    try:
        with TestClient(app) as client:
            assert client.get("/api/v1/health").status_code == 200
            assert client.get("/").status_code == 200

            up1 = client.post("/api/v1/upload", files={"file": ("doc1.txt", b"Orion Dynamics achieved $50M profit in Q1.", "text/plain")})
            assert up1.status_code == 200
            up2 = client.post("/api/v1/upload", files={"file": ("doc2.txt", b"Zephyr Labs achieved $80M profit in Q2.", "text/plain")})
            assert up2.status_code == 200

            res_docs = client.get("/api/v1/documents").json()
            assert res_docs["total_child_chunks"] >= 2
            assert res_docs["total_parent_sections"] >= 2

            res_inspect = client.get("/api/v1/documents/inspect?limit=10")
            assert res_inspect.status_code == 200
            inspect_json = res_inspect.json()
            assert len(inspect_json["child_chunks"]) >= 2
            assert len(inspect_json["parent_sections"]) >= 2

            res_vis = client.get("/api/v1/visualize")
            assert res_vis.status_code == 200
            assert "nodes" in res_vis.json()

            res_chat = client.post(
                "/api/v1/chat",
                json={
                    "query": "What profit did Orion Dynamics achieve?",
                    "chat_history": [{"role": "user", "content": "Tell me about Orion Dynamics."}],
                },
            )
            assert res_chat.status_code == 200
            assert "$50M" in res_chat.json()["answer"]

            res_eval = client.post(
                "/api/v1/evaluate",
                json={
                    "query": "What profit did Orion Dynamics achieve?",
                    "generation": "Orion Dynamics achieved $50M profit in Q1.",
                    "contexts": ["Orion Dynamics achieved $50M profit in Q1."],
                },
            )
            assert res_eval.status_code == 200
            eval_json = res_eval.json()
            assert 0.0 <= eval_json["ragas_score"] <= 1.0

            res_stream = client.post(
                "/api/v1/chat/stream",
                json={
                    "query": "What profit did Zephyr Labs achieve?",
                    "chat_history": [{"role": "user", "content": "Tell me about Zephyr Labs."}],
                },
            )
            assert res_stream.status_code == 200
            events = [json.loads(line[6:]) for line in res_stream.text.splitlines() if line.startswith("data: ")]
            event_types = [e.get("event") for e in events]
            assert {"start", "trace", "answer", "done"}.issubset(set(event_types))
            answer_ev = next(e for e in events if e.get("event") == "answer")
            assert "$80M" in answer_ev["answer"]

            res_del = client.delete("/api/v1/documents")
            assert res_del.status_code == 200
            after_del = client.get("/api/v1/documents").json()
            assert after_del["total_child_chunks"] == 0
            assert after_del["total_parent_sections"] == 0
            assert after_del["knowledge_graph_nodes"] == 0
    finally:
        container.hybrid_service.clear()
        container_mod._container = None


def test_offline_ablation_benchmark_runner():
    """Verify the reproducible evals/run_benchmark.py pipeline runs cleanly and meets sanity thresholds."""
    report = run_benchmark(live=False)
    assert report["total_questions"] == 12
    assert report["negative_control_clean_abstention"] is True
    full = report["ablation_results"]["nexusrag_full_graph"]
    assert full["context_recall_at_4"] >= 0.9
    assert full["quantitative_sandbox_accuracy"] == 1.0
