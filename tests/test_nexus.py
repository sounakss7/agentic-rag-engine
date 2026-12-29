"""
NexusRAG Comprehensive Automated Verification Test Suite.
Runs offline with mocked external APIs plus FastAPI integration tests covering:
- HTTP-decoupled Streamlit UI
- Lazy ServiceContainer + FastAPI lifespan warmup
- Multi-page PDF + table extraction & transparent PNG flattening
- Parent-Child hierarchical chunking & 2-hop GraphRAG traversal
- AST-validated, subprocess-isolated Python Code Sandbox (math, RCE block, timeout)
- Multi-tenant isolation (Qdrant filter, BM25, GraphRAG, disk state, job ownership)
- Constant-time API key authentication & sliding-window rate limiting
- Async background ingestion job queue (202 -> polling -> completed)
- Reproducible 30-question ablation benchmark pipeline
"""

import ast
import io
import json
import time
from pathlib import Path
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
from PIL import Image

import backend.app.core.container as container_mod
from backend.app.core.config import settings
from backend.app.core.security import rate_limiter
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

    container_mod.reset_container(tenant_data_dir=str(tmp_path / "tenants"))
    with TestClient(app) as client:
        assert hasattr(app.state, "container")
        res = client.get("/api/v1/health")
        assert res.status_code == 200
        assert res.json()["status"] == "healthy"


def test_layout_aware_table_pdf_and_image_parsing():
    """Verify 3-page PDF table extraction, CSV table extraction, and transparent RGBA PNG flattening."""
    parser = LayoutAwareParser()

    pdf_path = Path(__file__).resolve().parent.parent / "evals" / "sample_10k_filing.pdf"
    pdf_pages = parser.parse_document(pdf_path.read_bytes(), pdf_path.name)
    assert len(pdf_pages) == 3
    assert len(pdf_pages[1]["tables"]) >= 1
    assert "Cloud Compute & GPU" in pdf_pages[1]["tables"][0]

    csv_bytes = b"Quarter,Revenue,Growth\nQ1,$10.5B,12%\nQ2,$12.0B,15%\n"
    pages = parser.parse_document(csv_bytes, "financials.csv")
    assert len(pages) == 1
    assert "| Q1 | $10.5B | 12% |" in pages[0]["text"]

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
            "NexusRAG is a multi-tenant research system that integrates Knowledge Graphs with vector search. "
            "It incorporates an autonomous planner that decomposes complex queries into parallel tasks. "
            "Furthermore, it includes a Python Code Interpreter sandbox to eliminate math hallucinations. "
            "This ensures numerical precision across financial reports."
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
    service = HybridRetrievalService(persist_path=str(state_file), tenant_id="acme")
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

    reloaded = HybridRetrievalService(persist_path=str(state_file), tenant_id="acme")
    assert len(reloaded.sparse_search("Alpha Robotics revenue")) >= 1
    assert len(reloaded.sparse_search("Beta Semiconductor capacity")) >= 1

    reloaded.clear()
    assert len(reloaded.child_chunks) == 0
    assert reloaded.bm25 is None
    assert not state_file.exists()


def test_vector_store_tenant_filtering_and_no_random_hash(monkeypatch):
    """Verify VectorStoreService enforces tenant_id isolation and returns [] without Gemini key."""
    vs = VectorStoreService()
    unit_vec = [1.0] + [0.0] * (settings.EMBEDDING_DIM - 1)
    monkeypatch.setattr(vs, "get_embeddings_batch", lambda texts: [unit_vec for _ in texts])
    monkeypatch.setattr(vs, "get_embedding", lambda q: unit_vec)
    vs.index_chunks([{"chunk_id": "c1", "content": "Tenant Alpha Secret"}], tenant_id="alpha")
    vs.index_chunks([{"chunk_id": "c1", "content": "Tenant Beta Secret"}], tenant_id="beta")

    alpha_hits = vs.search("secret", tenant_id="alpha")
    beta_hits = vs.search("secret", tenant_id="beta")
    assert len(alpha_hits) == 1 and alpha_hits[0]["content"] == "Tenant Alpha Secret"
    assert len(beta_hits) == 1 and beta_hits[0]["content"] == "Tenant Beta Secret"

    vs.clear_collection(tenant_id="alpha")
    assert vs.search("secret", tenant_id="alpha") == []
    assert len(vs.search("secret", tenant_id="beta")) == 1

    monkeypatch.undo()
    monkeypatch.setattr(settings, "GEMINI_API_KEY", None)
    monkeypatch.setattr(settings, "GOOGLE_API_KEY", None)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    vs_no_key = VectorStoreService()
    assert vs_no_key.get_embedding("hello world") is None
    assert vs_no_key.index_chunks([{"chunk_id": "c1", "content": "Test content"}]) == 0
    assert vs_no_key.search("hello world") == []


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


def test_multi_tenant_auth_rate_limit_and_async_jobs(tmp_path, monkeypatch):
    """Verify multi-tenant isolation, X-Tenant-ID validation, auth, rate limit 429, and async upload jobs."""
    rate_limiter.reset()
    container = container_mod.reset_container(tenant_data_dir=str(tmp_path / "tenants"))
    try:
        with TestClient(app) as client:
            # 1. Invalid tenant header rejected
            bad = client.get("/api/v1/documents", headers={"X-Tenant-ID": "../evil"})
            assert bad.status_code == 400

            # 2. Tenant A vs Tenant B isolation
            up_a = client.post(
                "/api/v1/upload",
                headers={"X-Tenant-ID": "tenant_a"},
                files={"file": ("a.txt", b"Project Falcon achieved $99M revenue.", "text/plain")},
            )
            assert up_a.status_code == 200

            up_b = client.post(
                "/api/v1/upload",
                headers={"X-Tenant-ID": "tenant_b"},
                files={"file": ("b.txt", b"Project Condor builds solar turbines.", "text/plain")},
            )
            assert up_b.status_code == 200

            chat_b = client.post(
                "/api/v1/chat",
                headers={"X-Tenant-ID": "tenant_b"},
                json={"query": "What revenue did Project Falcon achieve?"},
            )
            assert chat_b.status_code == 200
            assert "$99M" not in chat_b.json()["answer"]

            # Clearing tenant_a leaves tenant_b intact
            assert client.delete("/api/v1/documents", headers={"X-Tenant-ID": "tenant_a"}).status_code == 200
            assert client.get("/api/v1/documents", headers={"X-Tenant-ID": "tenant_a"}).json()["total_child_chunks"] == 0
            assert client.get("/api/v1/documents", headers={"X-Tenant-ID": "tenant_b"}).json()["total_child_chunks"] >= 1

            # 3. Async background ingestion job lifecycle + tenant job isolation
            async_resp = client.post(
                "/api/v1/upload?async_mode=true",
                headers={"X-Tenant-ID": "tenant_a"},
                files={"file": ("async.txt", b"Async Quantum Node achieved 400 QPS.", "text/plain")},
            )
            assert async_resp.status_code == 202
            job_id = async_resp.json()["job_id"]

            # Tenant B cannot read Tenant A's job
            assert client.get(f"/api/v1/jobs/{job_id}", headers={"X-Tenant-ID": "tenant_b"}).status_code == 404

            job_data = {}
            for _ in range(30):
                poll = client.get(f"/api/v1/jobs/{job_id}", headers={"X-Tenant-ID": "tenant_a"})
                assert poll.status_code == 200
                job_data = poll.json()
                if job_data["status"] in ("completed", "failed"):
                    break
                time.sleep(0.05)
            assert job_data["status"] == "completed"
            assert job_data["result"]["child_chunks"] >= 1

            # 4. Optional API Key Auth enforcement
            monkeypatch.setattr(settings, "API_AUTH_TOKEN", "secret-token-123")
            assert client.get("/api/v1/health").status_code == 200  # Health stays public
            assert client.get("/api/v1/documents").status_code == 401
            assert client.get("/api/v1/documents", headers={"Authorization": "Bearer secret-token-123"}).status_code == 200

            # 5. Sliding-window rate limiting
            monkeypatch.setattr(settings, "API_AUTH_TOKEN", None)
            rate_limiter.reset()
            monkeypatch.setattr(settings, "RATE_LIMIT_PER_MINUTE", 2)
            assert client.get("/api/v1/documents", headers={"X-Tenant-ID": "rate_t"}).status_code == 200
            assert client.get("/api/v1/documents", headers={"X-Tenant-ID": "rate_t"}).status_code == 200
            limited = client.get("/api/v1/documents", headers={"X-Tenant-ID": "rate_t"})
            assert limited.status_code == 429
            assert "Retry-After" in limited.headers
    finally:
        rate_limiter.reset()
        container.clear_all_tenants()
        container_mod._container = None


def test_fastapi_rest_evaluate_inspect_and_sse_endpoints(tmp_path):
    """Verify FastAPI REST, multi-doc /upload, /inspect, /evaluate, live SSE /chat/stream, and DELETE /documents."""
    rate_limiter.reset()
    container = container_mod.reset_container(tenant_data_dir=str(tmp_path / "tenants"))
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
        rate_limiter.reset()
        container.clear_all_tenants()
        container_mod._container = None


def test_offline_ablation_benchmark_runner():
    """Verify the reproducible 30-question evals/run_benchmark.py pipeline runs cleanly."""
    report = run_benchmark(live=False, write_output=False)
    assert report["total_questions"] == 30
    assert report["total_pages_parsed"] == 4
    assert report["negative_control_abstention_rate"] == 1.0
    full = report["ablation_results"]["nexusrag_full_graph"]
    assert full["context_recall_at_4"] >= 0.9
    assert full["quantitative_sandbox_accuracy"] == 1.0
