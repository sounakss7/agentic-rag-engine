"""
NexusRAG Enterprise Control Center & Interactive Multi-Agent Research Interface.
Communicates exclusively with the decoupled FastAPI backend over HTTP / SSE with tenant isolation.
"""

import json
import os
import time
from typing import Any, Dict, Optional

import httpx
import pandas as pd
import streamlit as st

DEFAULT_API_URL = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")

# ==================== PAGE CONFIGURATION ====================
st.set_page_config(
    page_title="NexusRAG | Autonomous Deep-Research & Graph-RAG",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    .main { background: linear-gradient(135deg, #090d16 0%, #0d1527 100%); }
    .stApp { color: #f1f5f9; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
    .badge-qdrant {
        background: linear-gradient(90deg, #10b981 0%, #059669 100%);
        color: white; padding: 4px 10px; border-radius: 6px; font-weight: 600; font-size: 0.8rem;
    }
    .badge-web {
        background: linear-gradient(90deg, #f59e0b 0%, #d97706 100%);
        color: white; padding: 4px 10px; border-radius: 6px; font-weight: 600; font-size: 0.8rem;
    }
    .stButton>button {
        background: linear-gradient(90deg, #0284c7 0%, #2563eb 100%);
        color: white; font-weight: 600; border: none; border-radius: 8px;
        padding: 0.5rem 1.25rem; transition: all 0.2s ease-in-out;
    }
    .stButton>button:hover {
        background: linear-gradient(90deg, #0369a1 0%, #1d4ed8 100%);
        box-shadow: 0 0 15px rgba(56, 189, 248, 0.4);
    }
</style>
""",
    unsafe_allow_html=True,
)

# ==================== SESSION STATE ====================
if "api_base_url" not in st.session_state:
    st.session_state.api_base_url = DEFAULT_API_URL
if "tenant_id" not in st.session_state:
    st.session_state.tenant_id = "default"
if "api_auth_token" not in st.session_state:
    st.session_state.api_auth_token = os.getenv("API_AUTH_TOKEN", "")
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


def _headers() -> Dict[str, str]:
    headers = {"X-Tenant-ID": st.session_state.tenant_id or "default"}
    if st.session_state.api_auth_token:
        headers["X-API-Key"] = st.session_state.api_auth_token
    return headers


def _api_get(path: str, params: Optional[Dict[str, Any]] = None, timeout: float = 10.0) -> Optional[Dict[str, Any]]:
    url = f"{st.session_state.api_base_url}{path}"
    try:
        with httpx.Client(timeout=timeout) as client:
            resp = client.get(url, params=params, headers=_headers())
            resp.raise_for_status()
            return resp.json()
    except Exception:
        return None


# ==================== SIDEBAR ====================
with st.sidebar:
    st.markdown("## ⚡ NexusRAG")
    st.markdown("*Multi-Tenant FastAPI + GraphRAG*")
    st.markdown("---")

    with st.expander("🌐 Workspace & Connection", expanded=False):
        tenant_in = st.text_input("Workspace / Tenant ID", value=st.session_state.tenant_id)
        if tenant_in:
            st.session_state.tenant_id = tenant_in.strip()
        api_in = st.text_input("FastAPI Base URL", value=st.session_state.api_base_url)
        if api_in:
            st.session_state.api_base_url = api_in.strip().rstrip("/")
        auth_in = st.text_input("API Auth Token (optional)", value=st.session_state.api_auth_token, type="password")
        st.session_state.api_auth_token = auth_in.strip()
        st.caption("LLM/Vector API keys are configured server-side via `.env`.")

    health_data = _api_get("/api/v1/health", timeout=3.0)
    docs_stats = _api_get("/api/v1/documents", timeout=3.0) if health_data else None

    if not health_data:
        st.error(
            f"FastAPI backend unreachable at `{st.session_state.api_base_url}`. "
            "Start it with `uvicorn backend.app.main:app --port 8000`."
        )

    st.markdown("### 📂 Document Ingestion")
    uploaded_files = st.file_uploader(
        "Upload Reference Documents",
        type=["pdf", "png", "jpg", "jpeg", "txt", "md", "csv"],
        accept_multiple_files=True,
    )
    use_async_queue = st.checkbox("Run via Async Background Job Queue", value=True)

    if uploaded_files and st.button("🚀 Process & Index Documents"):
        with st.spinner("Uploading & indexing via FastAPI Gateway..."):
            total_chunks = 0
            total_triples = 0
            errors = []
            with httpx.Client(timeout=120.0) as client:
                for uf in uploaded_files:
                    uf.seek(0)
                    try:
                        resp = client.post(
                            f"{st.session_state.api_base_url}/api/v1/upload",
                            params={"async_mode": str(use_async_queue).lower()},
                            headers=_headers(),
                            files={"file": (uf.name, uf.read(), uf.type or "application/octet-stream")},
                        )
                        resp.raise_for_status()
                        data = resp.json()

                        if resp.status_code == 202 and "job_id" in data:
                            job_id = data["job_id"]
                            while data.get("status") in ("queued", "processing"):
                                time.sleep(0.3)
                                poll = client.get(
                                    f"{st.session_state.api_base_url}/api/v1/jobs/{job_id}",
                                    headers=_headers(),
                                )
                                poll.raise_for_status()
                                data = poll.json()
                            if data.get("status") == "failed":
                                raise RuntimeError(data.get("error", "Background job failed"))
                            summary = data.get("result") or {}
                            total_chunks += summary.get("child_chunks", 0)
                            total_triples += summary.get("graph_triples", 0)
                        else:
                            total_chunks += data.get("child_chunks", 0)
                            total_triples += data.get("graph_triples", 0)
                    except Exception as exc:
                        errors.append(f"{uf.name}: {exc}")

            if errors:
                st.error("Some uploads failed:\n" + "\n".join(errors))
            if total_chunks > 0 or not errors:
                st.success(
                    f"Tenant `{st.session_state.tenant_id}` indexed {total_chunks} atomic chunks "
                    f"& {total_triples} Graph relations!"
                )
                st.rerun()

    st.markdown("---")
    st.markdown("### 📊 Engine Status")
    if health_data:
        key_status = health_data.get("key_status", {})
        st.markdown(f"**Workspace Tenant:** `{st.session_state.tenant_id}`")
        st.markdown("**FastAPI Gateway:** 🟢 Connected")
        st.markdown(f"**Gemini API:** {'🟢 Active' if key_status.get('GEMINI_API_KEY') else '🔴 Missing'}")
        st.markdown(f"**Qdrant Cloud:** {'🟢 Active' if key_status.get('QDRANT_URL') else '🟡 Local Memory'}")
        st.markdown(f"**Tavily Web Search:** {'🟢 Active' if key_status.get('TAVILY_API_KEY') else '🔴 Missing'}")
        if docs_stats:
            st.markdown(
                f"**Knowledge Graph:** {docs_stats.get('knowledge_graph_nodes', 0)} Nodes | "
                f"{docs_stats.get('knowledge_graph_edges', 0)} Edges"
            )
        degraded = health_data.get("degraded_components", {})
        if degraded:
            st.warning(f"Active Fallbacks: {', '.join(degraded.keys())}")
    else:
        st.markdown("**FastAPI Gateway:** 🔴 Offline")

    if st.button("🗑️ Clear Tenant Indexed Data"):
        try:
            with httpx.Client(timeout=15.0) as client:
                client.delete(
                    f"{st.session_state.api_base_url}/api/v1/documents",
                    headers=_headers(),
                ).raise_for_status()
            st.session_state.chat_history = []
            st.rerun()
        except Exception as exc:
            st.error(f"Failed to clear index: {exc}")


# ==================== MAIN TABS ====================
tab_chat, tab_graph, tab_inspector, tab_ragas = st.tabs([
    "🧠 Autonomous Research Chat",
    "🕸️ Knowledge Graph Explorer",
    "📑 Parent-Child Inspector",
    "📊 RAGAS Benchmarking",
])

# ----------------- TAB 1: CHAT -----------------
with tab_chat:
    st.markdown("### 🧠 NexusRAG Autonomous Research Interface")
    st.markdown(
        f"Active tenant namespace: `{st.session_state.tenant_id}` — parallel multi-source retrieval, "
        "isolated Python sandbox, and live SSE streaming."
    )

    col_s1, col_s2 = st.columns([3, 1])
    with col_s1:
        selected_specialists = st.multiselect(
            "⚡ Active Research Specialist Engines",
            options=["vector", "graph", "web", "code"],
            default=["vector", "graph"],
            format_func=lambda x: {
                "vector": "⚡ Vector Store (Qdrant Dense + BM25)",
                "graph": "🕸️ GraphRAG (Knowledge Graph Subgraphs)",
                "web": "🌐 Live Web Grounding (Tavily Search Engine)",
                "code": "🐍 Python Sandbox (Deterministic Calculations)",
            }[x],
        )
    with col_s2:
        if len(selected_specialists) > 1:
            st.success(f"🚀 **Parallel Mode:** {len(selected_specialists)} specialists active")
        else:
            st.info("Single specialist active.")

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if "source_type" in msg:
                badge_class = "badge-qdrant" if "Qdrant" in msg["source_type"] else "badge-web"
                lat_str = f" | Latency: **{msg['latency']}s**" if "latency" in msg else ""
                st.markdown(
                    f"<span class='{badge_class}'>{msg['source_type']}</span> &nbsp; "
                    f"Confidence: **{msg.get('confidence_score', 0) * 100:.0f}%**{lat_str}",
                    unsafe_allow_html=True,
                )

            if msg.get("code_result"):
                with st.expander("🐍 Executed Python Sandbox Calculation"):
                    st.code(msg.get("code_snippet", ""), language="python")
                    st.info(f"**Output:**\n{msg['code_result']}")

            if msg.get("citations"):
                with st.expander(f"📚 Verified Sources & Citations ({len(msg['citations'])})"):
                    for c in msg["citations"]:
                        st.markdown(f"**[{c['citation_index']}] {c['source']} (Page {c['page']})**")
                        st.caption(f"{c['snippet']}...")

            if msg.get("node_trace"):
                with st.expander("🔍 Multi-Agent Execution Trace"):
                    for tr in msg["node_trace"]:
                        st.text(tr)

    query = st.chat_input("Ask a question, document summary, comparative query, or quantitative problem...")

    if query:
        prior_history = list(st.session_state.chat_history)
        st.session_state.chat_history.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)

        with st.chat_message("assistant"):
            status_box = st.status("⚡ Dispatching request to FastAPI SSE stream...", expanded=True)
            response_placeholder = st.empty()
            streamed_text = ""
            final_data: Dict[str, Any] = {}
            code_snippet = None
            code_out = None
            start_time = time.time()

            try:
                payload = {
                    "query": query,
                    "chat_history": [
                        {"role": m["role"], "content": m["content"]}
                        for m in prior_history[-6:]
                    ],
                    "enabled_specialists": selected_specialists,
                }
                with httpx.Client(timeout=120.0) as client:
                    with client.stream(
                        "POST",
                        f"{st.session_state.api_base_url}/api/v1/chat/stream",
                        headers=_headers(),
                        json=payload,
                    ) as resp:
                        resp.raise_for_status()
                        for line in resp.iter_lines():
                            if not line or not line.startswith("data: "):
                                continue
                            event = json.loads(line[6:])
                            ev_type = event.get("event")
                            if ev_type in ("start", "trace"):
                                status_box.write(event.get("step") or event.get("message", ""))
                            elif ev_type == "token":
                                streamed_text += event.get("content", "")
                                response_placeholder.markdown(streamed_text + "▌")
                            elif ev_type == "code_execution":
                                code_snippet = event.get("code")
                                code_out = event.get("output")
                            elif ev_type == "answer":
                                final_data = event
                            elif ev_type == "error":
                                raise RuntimeError(event.get("detail", "Unknown streaming error"))

                latency = round(time.time() - start_time, 2)
                status_box.update(
                    label=f"✅ Research Completed in {latency}s",
                    state="complete",
                    expanded=False,
                )

                final_text = final_data.get("answer", streamed_text)
                response_placeholder.markdown(final_text)

                src_type = final_data.get("source_type", "NexusRAG Multi-Source")
                conf = final_data.get("confidence_score", 0.0)
                trace = final_data.get("node_trace", [])
                citations = final_data.get("citations", [])

                badge_class = "badge-qdrant" if "Qdrant" in src_type else "badge-web"
                st.markdown(
                    f"<span class='{badge_class}'>{src_type}</span> &nbsp; "
                    f"Confidence: **{conf * 100:.0f}%** | Latency: **{latency}s**",
                    unsafe_allow_html=True,
                )

                if code_out:
                    with st.expander("🐍 Python Code Sandbox Calculation"):
                        if code_snippet:
                            st.code(code_snippet, language="python")
                        st.info(f"**Execution Output:**\n{code_out}")

                if citations:
                    with st.expander(f"📚 Verified Sources & Citations ({len(citations)})"):
                        for c in citations:
                            st.markdown(f"**[{c['citation_index']}] {c['source']} (Page {c['page']})**")
                            st.caption(f"{c['snippet']}...")

                if trace:
                    with st.expander("🔍 Multi-Agent Execution Trace"):
                        for step in trace:
                            st.text(step)

                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": final_text,
                    "source_type": src_type,
                    "confidence_score": conf,
                    "latency": latency,
                    "code_snippet": code_snippet,
                    "code_result": code_out,
                    "node_trace": trace,
                    "citations": citations,
                })
            except Exception as ex:
                status_box.update(label=f"❌ Error during execution: {ex}", state="error", expanded=True)
                st.error(f"Execution failed: {ex}")


# ----------------- TAB 2: KNOWLEDGE GRAPH -----------------
with tab_graph:
    st.markdown("### 🕸️ GraphRAG Knowledge Graph Explorer")
    st.markdown(f"Visualizes extracted entity-relation-entity triples for tenant `{st.session_state.tenant_id}`.")

    vis_data = _api_get("/api/v1/visualize", params={"limit": 100})
    if vis_data and vis_data.get("total_nodes", 0) > 0:
        g_nodes = vis_data["total_nodes"]
        g_edges = vis_data["total_edges"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Graph Entities", g_nodes)
        c2.metric("Total Relational Edges", g_edges)
        c3.metric("Graph Density", f"{g_edges / max(1, g_nodes):.2f}")

        edges_df = pd.DataFrame([
            {"Subject (Entity)": e["from"], "Predicate (Relation)": e["label"], "Object (Target)": e["to"]}
            for e in vis_data.get("edges", [])
        ])
        st.markdown("#### 🔗 Extracted Relational Triples")
        st.dataframe(edges_df, use_container_width=True)
    else:
        st.info("Upload and index documents to extract and inspect the Knowledge Graph.")


# ----------------- TAB 3: DOCUMENT INSPECTOR -----------------
with tab_inspector:
    st.markdown("### 📑 Parent-Child Document Hierarchy Inspector")
    st.markdown(f"Inspects child chunks and linked parent sections for tenant `{st.session_state.tenant_id}`.")

    inspect_data = _api_get("/api/v1/documents/inspect", params={"limit": 100})
    chunks = inspect_data.get("child_chunks", []) if inspect_data else []
    parents = inspect_data.get("parent_sections", {}) if inspect_data else {}

    if chunks:
        c1, c2 = st.columns(2)
        c1.metric("Total Atomic Child Chunks", inspect_data.get("total_child_chunks", len(chunks)))
        c2.metric("Total Parent Sections", inspect_data.get("total_parent_sections", len(parents)))

        selected_chunk_idx = st.selectbox(
            "Select Child Chunk to Inspect",
            options=range(len(chunks)),
            format_func=lambda i: (
                f"Chunk {i + 1}: {chunks[i]['content'][:60]}... "
                f"(Page {chunks[i]['metadata'].get('page', 1)})"
            ),
        )

        selected_chunk = chunks[selected_chunk_idx]
        p_id = selected_chunk.get("parent_id")
        parent_obj = parents.get(p_id, {})

        col_l, col_r = st.columns(2)
        with col_l:
            st.markdown("#### 🔍 Atomic Child Chunk (Vector/BM25 Index)")
            st.info(selected_chunk["content"])
            st.json(selected_chunk["metadata"])

        with col_r:
            st.markdown("#### 📖 Parent Context Block (Sent to LLM)")
            st.success(parent_obj.get("content", selected_chunk.get("parent_content", "No parent context")))
            if parent_obj.get("metadata", {}).get("is_table"):
                st.caption("📊 Contains structured table block")
    else:
        st.info("Upload documents to view the parent-child chunk hierarchy.")


# ----------------- TAB 4: RAGAS BENCHMARK -----------------
with tab_ragas:
    st.markdown("### 📊 Automated RAGAS Quality Benchmarking")
    st.markdown("Evaluates Faithfulness, Context Precision, and Harmonic Mean ($F_1$) via `/api/v1/evaluate`.")

    if st.button("⚡ Run Quantitative Benchmark"):
        with st.spinner("Benchmarking queries against FastAPI backend..."):
            test_queries = [
                "What are the core technical advantages of GraphRAG over pure vector search?",
                "How does parent-child hierarchical chunking prevent information loss?",
                "What is the function of the Citation Verification Critic?",
            ]
            results = []
            with httpx.Client(timeout=120.0) as client:
                for t_q in test_queries:
                    t0 = time.time()
                    chat_resp = client.post(
                        f"{st.session_state.api_base_url}/api/v1/chat",
                        headers=_headers(),
                        json={"query": t_q},
                    )
                    chat_resp.raise_for_status()
                    chat_data = chat_resp.json()
                    lat = round(time.time() - t0, 2)

                    contexts = [c.get("snippet", "") for c in chat_data.get("citations", [])] or [
                        "No indexed contexts available"
                    ]
                    eval_resp = client.post(
                        f"{st.session_state.api_base_url}/api/v1/evaluate",
                        headers=_headers(),
                        json={
                            "query": t_q,
                            "generation": chat_data.get("answer", ""),
                            "contexts": contexts,
                        },
                    )
                    eval_resp.raise_for_status()
                    eval_out = eval_resp.json()

                    results.append({
                        "Query": t_q,
                        "Faithfulness": eval_out["faithfulness"],
                        "Context Precision": eval_out["context_precision"],
                        "Harmonic RAGAS": eval_out["ragas_score"],
                        "Latency (s)": lat,
                    })

            df = pd.DataFrame(results)
            col1, col2, col3 = st.columns(3)
            col1.metric("Average Faithfulness", f"{df['Faithfulness'].mean() * 100:.1f}%")
            col2.metric("Average Precision", f"{df['Context Precision'].mean() * 100:.1f}%")
            col3.metric("Average RAGAS F1", f"{df['Harmonic RAGAS'].mean() * 100:.1f}%")
            st.dataframe(df, use_container_width=True)
