"""
NexusRAG Chat & Deep-Research Endpoints.
Provides tenant-isolated JSON responses and real-time Server-Sent Events (SSE) streaming.
"""

import asyncio
import json
import threading
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from backend.app.core.container import ServiceContainer, get_container
from backend.app.core.security import validate_tenant_id

router = APIRouter()


class ChatRequest(BaseModel):
    query: str = Field(description="The user's question or research request")
    chat_history: Optional[List[Dict[str, Any]]] = Field(default_factory=list)
    enabled_specialists: Optional[List[str]] = Field(default=None)


class CitationItem(BaseModel):
    citation_index: int
    source: str
    page: int
    snippet: str
    url: Optional[str] = ""


class ChatResponse(BaseModel):
    answer: str
    confidence_score: float
    source_type: str
    citations: List[CitationItem]
    code_generated: Optional[str] = None
    code_execution_result: Optional[str] = None
    critic_passed: bool
    critic_feedback: str
    node_trace: List[str]


@router.post("/chat", response_model=ChatResponse)
async def execute_chat(
    request: ChatRequest,
    tenant_id: str = Depends(validate_tenant_id),
    container: ServiceContainer = Depends(get_container),
):
    """Executes the tenant-isolated NexusRAG multi-agent research workflow synchronously."""
    try:
        res = container.get_orchestrator(tenant_id).run(
            query=request.query,
            enabled_specialists=request.enabled_specialists,
            chat_history=request.chat_history,
        )
        return ChatResponse(
            answer=res.get("final_answer", ""),
            confidence_score=res.get("confidence_score", 0.0),
            source_type=res.get("source_type", "NexusRAG Multi-Source"),
            citations=[CitationItem(**c) for c in res.get("citations", [])],
            code_generated=res.get("code_generated"),
            code_execution_result=res.get("code_execution_result"),
            critic_passed=res.get("critic_passed", True),
            critic_feedback=res.get("critic_feedback", ""),
            node_trace=res.get("node_trace", []),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Research agent workflow failed: {e}") from e


@router.post("/chat/stream")
async def execute_chat_stream(
    request: ChatRequest,
    tenant_id: str = Depends(validate_tenant_id),
    container: ServiceContainer = Depends(get_container),
):
    """
    Streams multi-agent thought steps, tokens, code execution logs, and final verified answer
    in real time via Server-Sent Events (SSE) for the requesting tenant.
    """
    orchestrator = container.get_orchestrator(tenant_id)

    async def event_generator():
        yield f"data: {json.dumps({'event': 'start', 'message': f'Initializing NexusRAG Orchestration Engine (tenant: {tenant_id})...'})}\n\n"

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()
        sentinel = object()

        def _producer():
            try:
                for event in orchestrator.run_stream(
                    query=request.query,
                    enabled_specialists=request.enabled_specialists,
                    chat_history=request.chat_history,
                ):
                    loop.call_soon_threadsafe(queue.put_nowait, ("event", event))
            except Exception as exc:
                loop.call_soon_threadsafe(queue.put_nowait, ("error", str(exc)))
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, ("done", sentinel))

        worker = threading.Thread(target=_producer, daemon=True)
        worker.start()

        while True:
            kind, payload = await queue.get()
            if kind == "done":
                break
            if kind == "error":
                yield f"data: {json.dumps({'event': 'error', 'detail': payload})}\n\n"
                break

            ev_type = payload.get("type")
            if ev_type == "status":
                yield f"data: {json.dumps({'event': 'trace', 'step': payload.get('message', '')})}\n\n"
            elif ev_type == "token":
                yield f"data: {json.dumps({'event': 'token', 'content': payload.get('content', '')})}\n\n"
            elif ev_type == "final_result":
                data = payload.get("data", {})
                if data.get("code_execution_result"):
                    yield f"data: {json.dumps({'event': 'code_execution', 'code': data.get('code_generated'), 'output': data.get('code_execution_result')})}\n\n"
                answer_payload = {
                    "event": "answer",
                    "answer": data.get("final_answer", ""),
                    "confidence_score": data.get("confidence_score", 0.0),
                    "source_type": data.get("source_type", "NexusRAG Multi-Source"),
                    "citations": data.get("citations", []),
                    "critic_passed": data.get("critic_passed", True),
                    "critic_feedback": data.get("critic_feedback", ""),
                    "node_trace": data.get("node_trace", []),
                }
                yield f"data: {json.dumps(answer_payload)}\n\n"

        yield f"data: {json.dumps({'event': 'done'})}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")
