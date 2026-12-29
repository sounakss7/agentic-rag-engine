<div align="center">

# NexusRAG: Multi-Tenant GraphRAG & Hybrid Retrieval Engine

[![CI](https://github.com/sounakss7/agentic-rag-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/sounakss7/agentic-rag-engine/actions/workflows/ci.yml)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111%2B-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-orange.svg)](https://github.com/langchain-ai/langgraph)
[![Qdrant](https://img.shields.io/badge/VectorDB-Qdrant-red.svg)](https://qdrant.tech/)
[![NetworkX](https://img.shields.io/badge/GraphRAG-NetworkX-blue.svg)](https://networkx.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A multi-tenant FastAPI + LangGraph retrieval and research engine combining **Layout-Aware PDF/Table Ingestion**, **Parent-Child Hierarchical Chunking**, **3-Way Hybrid Retrieval (Qdrant + Lucene-Smoothed BM25 + 2-Hop GraphRAG)**, **FlashRank Reranking**, an **AST-Validated Isolated Python Sandbox**, **Async Background Ingestion Jobs**, and **API Key Auth / Rate Limiting**.

**FastAPI OpenAPI Docs**: `http://localhost:8000/docs` | **Streamlit Control Center**: `http://localhost:8501`

</div>

---

## Live Demo Preview

![NexusRAG Live Demo Walkthrough](docs/demo_preview.gif)

<details>
<summary>View Individual Screenshots (Research Chat, Knowledge Graph Explorer, Parent-Child Inspector)</summary>

| Autonomous Research Chat (SSE + Sandbox) | GraphRAG Knowledge Graph Explorer | Parent-Child Chunk Inspector |
| :---: | :---: | :---: |
| ![Research Chat](docs/ui_chat.png) | ![Knowledge Graph](docs/ui_graph.png) | ![Parent-Child Inspector](docs/ui_inspector.png) |

</details>

---

## Overview

Standard vector-only RAG pipelines fail on four production patterns:
1. **Fragmented tables**: Fixed character chunking splits PDF and Markdown tables across chunk boundaries.
2. **Cross-document multi-hop entities**: Semantic similarity on a parent entity often fails to connect subsidiary or counterparty facts stored in separate documents.
3. **LLM arithmetic errors**: Delegating growth rates, ratios, and differences to autoregressive token prediction causes calculation mistakes.
4. **Single-tenant global state & blocking uploads**: Toy prototypes share one global index across all users and block HTTP request threads during PDF OCR.

**NexusRAG** addresses these with:
- **Multi-tenant namespace isolation (`X-Tenant-ID`)**: Enforces Qdrant payload keyword filtering (`tenant_id`), isolated per-tenant BM25 indices, Knowledge Graphs, disk state (`data/tenants/<tenant_id>/`), and tenant-scoped ingestion jobs while sharing heavy embedding/reranker singletons.
- **API security & traffic controls**: Constant-time Bearer / `X-API-Key` authentication (`API_AUTH_TOKEN`), upload payload size limits (`MAX_UPLOAD_MB`), and a sliding-window per-IP/tenant rate limiter (`HTTP 429` + `Retry-After`).
- **Async background ingestion queue**: `POST /api/v1/upload?async_mode=true` returns `202 Accepted` with a `job_id` processed on a worker pool, polled via `GET /api/v1/jobs/{job_id}`.
- **Parent-child hierarchical indexing**: Indexes ~250-char child chunks for high-precision matching and resolves ~1,200-char parent blocks (preserving intact tables) for synthesis.
- **3-way hybrid retrieval + 2-hop GraphRAG**: Fuses Qdrant dense vectors, Lucene-smoothed BM25, and 1-hop/2-hop `networkx.MultiDiGraph` entity traversal via Reciprocal Rank Fusion ($k=60$) and FlashRank reranking.
- **Isolated calculation sandbox**: Validates LLM-generated pandas/numpy scripts via static AST checks before running inside an isolated `python -I` subprocess with stripped env and a 5-second timeout.
- **Programmatic + LLM citation critic**: Verifies that numerical bracket citations `[1]`, `[2]` exist within source bounds before LLM grounding verification.

---

## Architecture

```mermaid
flowchart TD
    UI[Streamlit UI\napp.py via HTTP/SSE + X-Tenant-ID] --> Auth[API Auth + Rate Limiter\nBearer / X-API-Key + 429]
    Auth --> Gateway[FastAPI Gateway\nbackend/app/main.py]
    Gateway -->|async_mode=true| Jobs[Background Worker Pool\n202 Accepted + GET /jobs/id]

    subgraph Orchestrator [Per-Tenant LangGraph Multi-Agent Workflow]
        Gateway --> Planner[1. Master Planner\nQuery Decomposition & HyDE]
        Planner --> Dispatch[2. Parallel Specialist Dispatch]
        Dispatch --> Vector[Tenant-Filtered Qdrant + BM25\n+ FlashRank Reranker]
        Dispatch --> Graph[2-Hop GraphRAG\nNetworkX MultiDiGraph]
        Dispatch --> Web[Tavily Web Search]
        Vector --> Grader[3. Batched Context Grader]
        Graph --> Grader
        Web --> Grader
        Grader -->|No Relevant Context| WebFallback[4. Corrective Web Fallback]
        Grader -->|Quantitative Query| Sandbox[5. AST + Subprocess Python Sandbox]
        WebFallback -->|Quantitative Query| Sandbox
        Grader -->|Standard Query| Synth[6. Grounded Answer Synthesizer]
        WebFallback --> Synth
        Sandbox --> Synth
        Synth --> Critic[7. Citation Index & Grounding Critic]
        Critic -->|Retry < 2| Synth
    end

    Critic --> SSE[Live SSE Stream / JSON Response]
```

---

## Reproducible 30-Question PDF + Markdown Benchmarks

Evaluation corpus: a generated 3-page SEC 10-K style PDF with vector-drawn financial tables ([evals/sample_10k_filing.pdf](evals/sample_10k_filing.pdf)) paired with subsidiary/covenant notes ([evals/sample_subsidiary_notes.md](evals/sample_subsidiary_notes.md)), tested across 30 curated questions in [evals/benchmark_qa.json](evals/benchmark_qa.json) (9 factual, 5 tabular PDF, 7 quantitative Python sandbox, 6 cross-document multi-hop, and 3 out-of-corpus negative controls).

```bash
python evals/run_benchmark.py          # Offline mode (no API keys required)
python evals/run_benchmark.py --live   # Live Gemini embeddings + Qdrant Cloud + LLM GraphRAG
```

### Measured Live Results (`--live` with `gemini-embedding-001` + Qdrant Cloud + `gemini-2.5-flash`)

From [evals/benchmark_results.json](evals/benchmark_results.json) (`4` PDF+MD pages, `19` child chunks, `4` parent sections, `32` graph nodes / `23` edges):

| Configuration | Context Recall@4 | MRR | Multi-Hop Recall | Quant Sandbox Accuracy | Retrieval P50 | Retrieval P95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `naive_bm25_flat` (250-char flat chunks, BM25 only) | 0.926 | 0.701 | 1.000 | 0.000 | 0.35 ms | 0.61 ms |
| `hybrid_parent_rerank` (Qdrant Dense + BM25 + Parent + FlashRank) | **0.963** | **0.781** | 1.000 | 0.000 | 806.59 ms | 968.00 ms |
| `nexusrag_full_graph` (Hybrid + 2-Hop GraphRAG + Isolated Sandbox) | **0.963** | **0.781** | **1.000** | **1.000** | 868.38 ms | 1,136.24 ms |

- **Offline mode** (`python evals/run_benchmark.py`, local BM25 + FlashRank + 2-hop NetworkX + Sandbox): Context Recall@4 **`0.963`**, MRR **`0.769`**, Multi-Hop Recall **`1.000`**, Quant Accuracy **`1.000`**, Retrieval P50 **`5.78 ms`**.
- **Isolated Python Sandbox P50**: **1,321.93 ms** (`7/7` exact quantitative accuracy).
- **Negative control abstention rate**: **`1.000`** (`3/3` out-of-corpus queries rejected cleanly).

---

## Code Execution Sandbox Security Model

LLM-generated calculation scripts in [code_executor.py](backend/app/services/agents/code_executor.py) never run in unrestricted `exec()`:
1. **Static AST Validation** (`CodeExecutionSandbox.validate_code`): Allows only `pandas`, `numpy`, `math`, `statistics`, `datetime`, `decimal`, `collections`, `itertools`, and `re`; rejects `open`, `eval`, `exec`, `compile`, `__import__`, `getattr`/`setattr`/`delattr`, frame attributes, and dunder access.
2. **Process & Environment Isolation**: Runs in a fresh `python -I` subprocess inside an empty temp directory with API keys stripped from `env`, a minimal `__builtins__` dictionary, and a hard timeout (`SANDBOX_TIMEOUT_SECONDS = 5`).

---

## REST API & SSE Endpoints

All operational routes enforce `X-Tenant-ID` isolation, optional `Authorization: Bearer` / `X-API-Key` authentication, and per-IP/tenant sliding-window rate limiting (`/api/v1/health` remains public for container probes).

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Service metadata and OpenAPI doc links |
| `GET` | `/api/v1/health` | Key status, auth/rate-limit settings, and degraded fallback registry |
| `POST` | `/api/v1/upload` | Ingest & index synchronously (`200`) or asynchronously via `?async_mode=true` (`202` + `job_id`) |
| `GET` | `/api/v1/jobs` / `/api/v1/jobs/{job_id}` | List or poll tenant-scoped background ingestion jobs |
| `GET` | `/api/v1/documents` | Tenant-scoped chunk, parent section, and graph counts |
| `GET` | `/api/v1/documents/inspect` | Inspect sample child chunks and linked parent context blocks |
| `DELETE` | `/api/v1/documents` | Wipe only the requesting tenant's vectors, BM25, graph, and disk state |
| `GET` | `/api/v1/visualize` | Export tenant Knowledge Graph nodes and edges |
| `POST` | `/api/v1/chat` | Synchronous multi-agent research query |
| `POST` | `/api/v1/chat/stream` | Live Server-Sent Events (SSE) stream of traces, tokens, sandbox output, and citations |
| `POST` | `/api/v1/evaluate` | Compute Faithfulness, Context Precision, and RAGAS $F_1$ score |

---

## Quickstart & Cloud Deployment

### Local Setup
```bash
git clone https://github.com/sounakss7/agentic-rag-engine.git
cd agentic-rag-engine

python -m venv .venv
source .venv/bin/activate        # Linux / macOS
.\.venv\Scripts\Activate.ps1     # Windows PowerShell

pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env             # Configure GEMINI_API_KEY (+ optional QDRANT_URL, TAVILY_API_KEY, API_AUTH_TOKEN)

uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload
streamlit run app.py
```

### Docker Compose
```bash
docker compose up --build -d
```

### One-Click Cloud Deployment (Render Blueprint)
The repository includes [render.yaml](render.yaml) to deploy both `nexusrag-backend` (FastAPI) and `nexusrag-dashboard` (Streamlit wired automatically via `API_BASE_URL`) on Render. Import the repository as a Render Blueprint and set `GEMINI_API_KEY` (plus optional `QDRANT_URL`, `QDRANT_API_KEY`, `TAVILY_API_KEY`, `API_AUTH_TOKEN`) in the Render dashboard.

---

## Linting & Tests

```bash
ruff check backend app.py tests evals
pytest
```

GitHub Actions CI ([.github/workflows/ci.yml](.github/workflows/ci.yml)) runs Ruff lint checks and the full offline `pytest` suite (`tests/test_nexus.py`) on every push and pull request.

---

## License

Distributed under the [MIT License](LICENSE).
