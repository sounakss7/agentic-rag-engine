<div align="center">

# NexusRAG: Multi-Agent GraphRAG & Hybrid Retrieval Engine

[![CI](https://github.com/sounakss7/agentic-rag-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/sounakss7/agentic-rag-engine/actions/workflows/ci.yml)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111%2B-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-orange.svg)](https://github.com/langchain-ai/langgraph)
[![Qdrant](https://img.shields.io/badge/VectorDB-Qdrant-red.svg)](https://qdrant.tech/)
[![NetworkX](https://img.shields.io/badge/GraphRAG-NetworkX-blue.svg)](https://networkx.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A decoupled FastAPI + LangGraph retrieval and research engine combining **Layout-Aware Ingestion**, **Parent-Child Hierarchical Chunking**, **3-Way Hybrid Retrieval (Qdrant + Lucene-Smoothed BM25 + 2-Hop GraphRAG)**, **FlashRank Cross-Encoder Reranking**, an **AST-Validated Isolated Python Sandbox**, and **Citation Index Verification**.

**FastAPI OpenAPI Docs**: `http://localhost:8000/docs` | **Streamlit Control Center**: `http://localhost:8501`

</div>

---

## Overview

Standard vector-only RAG pipelines fail on three common document-intelligence patterns:
1. **Fragmented tables**: Fixed character chunking splits Markdown/PDF tables across chunk boundaries.
2. **Cross-document multi-hop entities**: Semantic similarity on a parent entity often ranks first-hop mentions higher than subsidiary or counterparty facts stored in another document.
3. **LLM arithmetic errors**: Delegating growth rates, ratios, and differences to autoregressive token prediction introduces calculation mistakes.

**NexusRAG** addresses these failure modes with a decoupled architecture:
- **HTTP-decoupled UI & API**: [app.py](app.py) communicates exclusively with [backend/app/main.py](backend/app/main.py) over REST and Server-Sent Events (SSE).
- **Parent-child hierarchical indexing**: Indexes ~250-character child chunks for precise matching and resolves ~1,200-character parent sections (preserving intact Markdown tables) for synthesis.
- **3-way hybrid retrieval + 2-hop GraphRAG**: Fuses Qdrant dense vectors, Lucene-smoothed BM25, and 1-hop/2-hop `networkx.MultiDiGraph` entity traversal via Reciprocal Rank Fusion ($k=60$), followed by FlashRank cross-encoder reranking.
- **Isolated calculation sandbox**: Validates LLM-generated pandas/numpy scripts via Python AST inspection before executing them in an isolated subprocess (`python -I`) with stripped builtins and a 5-second timeout.
- **Programmatic + LLM citation verification**: Validates that bracket citations `[1]`, `[2]` exist and fall within retrieved source bounds before running LLM grounding checks.

---

## Architecture

```mermaid
flowchart TD
    UI[Streamlit UI\napp.py via HTTP/SSE] --> Gateway[FastAPI Gateway\nbackend/app/main.py]

    subgraph Orchestrator [LangGraph Multi-Agent Workflow]
        Gateway --> Planner[1. Master Planner\nQuery Decomposition & HyDE]
        Planner --> Dispatch[2. Parallel Specialist Dispatch]
        Dispatch --> Vector[Qdrant Dense + Lucene BM25\n+ FlashRank Reranker]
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

    Critic --> SSE[SSE Stream / JSON Response]
```

---

## Reproducible Benchmarks & Ablation Study

Evaluation corpus: [evals/sample_corp_filing.md](evals/sample_corp_filing.md) + [evals/sample_subsidiary_notes.md](evals/sample_subsidiary_notes.md) (12 curated questions in [evals/benchmark_qa.json](evals/benchmark_qa.json) covering factual lookup, tabular reasoning, 4 quantitative calculations, 3 cross-document multi-hop queries, and 1 out-of-corpus negative control).

Run locally (offline retrieval + sandbox mode, no external API keys required):
```bash
python evals/run_benchmark.py
```

Measured results from [evals/benchmark_results.json](evals/benchmark_results.json) (offline mode: local BM25 + FlashRank `ms-marco-TinyBERT-L-2-v2` + 2-hop NetworkX GraphRAG + isolated Python sandbox):

| Configuration | Context Recall@4 | MRR | Multi-Hop Recall | Quant Sandbox Accuracy | Retrieval P50 | Retrieval P95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `naive_bm25_flat` (250-char flat chunks, BM25 only) | 0.818 | 0.727 | 1.000 | 0.000 | 0.15 ms | 0.31 ms |
| `hybrid_parent_rerank` (Parent-Child + BM25 + FlashRank) | 0.818 | 0.818 | 0.333 | 0.000 | 6.46 ms | 19.58 ms |
| `nexusrag_full_graph` (Parent-Child + BM25 + FlashRank + 2-Hop GraphRAG + Sandbox) | **0.909** | **0.831** | **0.667** | **1.000** | 8.72 ms | 71.27 ms |

- **Isolated Python Sandbox P50 execution time** (cold `python -I` subprocess + `pandas`/`numpy` import): **1,380.34 ms** (`4/4` exact quantitative accuracy).
- **Negative control abstention**: `true` (the out-of-corpus dividend query returned zero false-positive evidence matches).
- **Engineering takeaway**: Pure cross-encoder reranking (`hybrid_parent_rerank`) improved MRR over flat BM25 (`0.727 -> 0.818`) but dropped multi-hop recall (`1.000 -> 0.333`) because first-hop parent-company chunks outranked second-hop subsidiary chunks. Adding 2-hop GraphRAG traversal recovered cross-document entity links and raised overall Context Recall@4 to `0.909`.

To run with live Gemini embeddings and Qdrant Cloud configured in `.env`:
```bash
python evals/run_benchmark.py --live
```

---

## Code Execution Sandbox Security Model

LLM-generated calculation scripts in [code_executor.py](backend/app/services/agents/code_executor.py) are never executed via unrestricted in-process `exec()`. Before execution:
1. **Static AST Validation** (`CodeExecutionSandbox.validate_code`): Rejects any import outside `pandas`, `numpy`, `math`, `statistics`, `datetime`, `decimal`, `collections`, `itertools`, and `re`; blocks `open`, `eval`, `exec`, `compile`, `__import__`, `getattr`/`setattr`/`delattr`, frame inspection attributes, and dunder access (`__class__`, `__subclasses__`, etc.).
2. **Process & Environment Isolation**: Runs in a fresh `python -I` child process inside an empty temporary directory with API keys stripped from environment variables, a restricted `__builtins__` dictionary, and a hard timeout (`SANDBOX_TIMEOUT_SECONDS = 5`).

---

## REST API & SSE Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Service metadata and OpenAPI doc links |
| `GET` | `/api/v1/health` | API key status and degraded fallback registry |
| `POST` | `/api/v1/upload` | Parse, chunk, upsert to Qdrant/BM25, and extract GraphRAG triples incrementally |
| `GET` | `/api/v1/documents` | Indexed child chunks, parent sections, and graph node/edge counts |
| `GET` | `/api/v1/documents/inspect` | Inspect sample child chunks and linked parent context sections |
| `DELETE` | `/api/v1/documents` | Clear child chunks, parent sections, BM25, Qdrant collection, graph, and disk state |
| `GET` | `/api/v1/visualize` | Export NetworkX nodes and edges for graph visualization |
| `POST` | `/api/v1/chat` | Synchronous multi-agent research query |
| `POST` | `/api/v1/chat/stream` | Live Server-Sent Events (SSE) stream of node status traces, tokens, sandbox output, and citations |
| `POST` | `/api/v1/evaluate` | Compute Faithfulness, Context Precision, and RAGAS $F_1$ score |

### Example SSE Stream Request
```bash
curl -N -X POST "http://localhost:8000/api/v1/chat/stream" \
     -H "Content-Type: application/json" \
     -d '{"query": "Calculate revenue growth from FY2024 to FY2025.", "chat_history": []}'
```

---

## Repository Structure

```text
agentic-rag-engine/
├── .github/workflows/ci.yml              # Ruff lint + offline pytest CI workflow
├── backend/app/
│   ├── api/v1/
│   │   ├── endpoints/
│   │   │   ├── chat.py                   # /chat and real-time SSE /chat/stream
│   │   │   ├── documents.py              # /upload, /documents, /documents/inspect, DELETE
│   │   │   ├── evaluate.py               # /evaluate RAGAS metrics endpoint
│   │   │   ├── graph.py                  # /visualize graph export endpoint
│   │   │   └── health.py                 # /health diagnostics endpoint
│   │   └── router.py
│   ├── core/
│   │   ├── config.py                     # Pydantic Settings & degraded component tracking
│   │   ├── container.py                  # Lazy ServiceContainer + FastAPI lifespan warmup
│   │   ├── llm.py                        # Shared GenAI client & model cascade helper
│   │   └── logging.py
│   ├── services/
│   │   ├── agents/                       # Planner, Researchers, Sandbox, Synthesizer, Critic, LangGraph
│   │   ├── evaluation/                   # RAGAS evaluator
│   │   ├── ingestion/                    # Layout-aware PDF/table/image parser & hierarchical chunker
│   │   └── retrieval/                    # Qdrant store, 2-hop GraphRAG, 3-way RRF, FlashRank
│   └── main.py                           # FastAPI entrypoint
├── evals/
│   ├── sample_corp_filing.md             # Sample benchmark corpus (Doc 1)
│   ├── sample_subsidiary_notes.md        # Sample benchmark corpus (Doc 2)
│   ├── benchmark_qa.json                 # 12-question evaluation set
│   ├── benchmark_results.json            # Measured ablation output
│   └── run_benchmark.py                  # Reproducible evaluation script
├── tests/test_nexus.py                   # Unit & FastAPI integration test suite
├── app.py                                # HTTP-decoupled Streamlit UI
├── docker-compose.yml                    # FastAPI + Streamlit containers with healthcheck
├── Dockerfile
├── pyproject.toml                        # Pytest & Ruff configuration
├── requirements.txt
└── LICENSE
```

---

## Configuration & Quickstart

### Key Configuration (`backend/app/core/config.py`)

| Setting | Default | Notes |
| :--- | :--- | :--- |
| `PRIMARY_LLM` | `gemini-2.5-flash` | Primary Gemini model |
| `CASCADE_MODELS` | `["gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-flash-latest"]` | Fallback models tried on retriable errors (`429`, `404`, `5xx`) |
| `EMBEDDING_MODEL` | `gemini-embedding-001` | 768-d dense embeddings (explicitly degrades to BM25+Graph when unavailable) |
| `PARENT_CHUNK_SIZE` / `CHILD_CHUNK_SIZE` | `1200` / `250` | Hierarchical chunk sizing |
| `SANDBOX_TIMEOUT_SECONDS` | `5` | Hard subprocess timeout for Python calculations |
| `INDEX_STATE_PATH` | `data/index_state.json` | Local persistence for chunks, parent blocks, and graph state |

### Local Setup
```bash
git clone https://github.com/sounakss7/agentic-rag-engine.git
cd agentic-rag-engine

python -m venv .venv
source .venv/bin/activate        # Linux / macOS
.\.venv\Scripts\Activate.ps1     # Windows PowerShell

pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env             # Add GEMINI_API_KEY (and optional QDRANT_URL / TAVILY_API_KEY)
```

Start the FastAPI backend and Streamlit UI in separate terminals:
```bash
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload
streamlit run app.py
```

### Docker Compose
```bash
docker compose up --build -d
```
`nexus-dashboard` waits for `nexus-backend` to pass `/api/v1/health` and connects to `http://nexus-backend:8000` via `API_BASE_URL`.

---

## Linting & Tests

```bash
ruff check backend app.py tests evals
pytest
```

The test suite runs offline with mocked LLM/Tavily dependencies and real FastAPI `TestClient` integration checks.

---

## License

Distributed under the [MIT License](LICENSE).
