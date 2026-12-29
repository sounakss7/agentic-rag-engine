"""
NexusRAG Master Planner Agent.
Performs autonomous query decomposition, HyDE semantic expansion, and quantitative task detection.
"""

import json
from typing import Any, Dict, List

from pydantic import BaseModel, Field

from backend.app.core.llm import (
    genai_types,
    generate_content_with_cascade,
    get_genai_client,
    strip_json_fences,
)
from backend.app.core.logging import logger


class PlanDecomposition(BaseModel):
    is_quantitative: bool = Field(description="True ONLY if query explicitly asks to compute, calculate, or perform mathematical operations")
    sub_tasks: List[str] = Field(description="List of decomposed sub-questions or focused queries to retrieve complete context")
    hyde_expansion: str = Field(description="Concise hypothetical technical paragraph answering the query directly for vector expansion")


class MasterPlannerAgent:
    """Master Planner Agent orchestrating task decomposition and intent analysis."""

    def plan_query(self, query: str, chat_history: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Decomposes user query and produces an execution roadmap.
        Includes fast-track detection for document summaries.
        """
        q_lower = query.lower().strip()

        summary_triggers = [
            "summary", "summarize", "overview", "what is this document", "what is the document",
            "from the above document", "from this document", "tell me about the document",
            "explain the document", "briefly describe the document", "main points"
        ]
        if any(tr in q_lower for tr in summary_triggers):
            return {
                "is_quantitative": False,
                "is_document_summary": True,
                "sub_tasks": [query, "Document executive summary, introduction, and principal findings"],
                "hyde_expansion": query,
            }

        math_triggers = [
            "calculate", "compute", "difference between", "percentage increase",
            "growth rate", "sum of", "average of", "ratio of", "multiply", "divide"
        ]
        has_math_words = any(m in q_lower for m in math_triggers)
        has_digits = any(c.isdigit() for c in query)
        is_strictly_quant = has_math_words and (has_digits or "calculate" in q_lower or "compute" in q_lower)

        if not get_genai_client():
            return {
                "is_quantitative": is_strictly_quant,
                "is_document_summary": False,
                "sub_tasks": [query],
                "hyde_expansion": query,
            }

        history_context = ""
        if chat_history:
            recent = chat_history[-3:]
            history_context = "Prior Conversation:\n" + "\n".join(
                f"{m.get('role', 'user')}: {m.get('content', '')}" for m in recent
            ) + "\n\n"

        prompt = (
            "You are a Principal AI Research Planner.\n"
            "Analyze the user's question and produce a structured execution plan:\n"
            "1. Detect if the question explicitly requires mathematical calculation (`is_quantitative`). Default to false unless math is explicitly required.\n"
            "2. Decompose comparative or multi-part questions into 1-2 targeted sub-queries (`sub_tasks`).\n"
            "3. Generate a hypothetical factual sentence answering the question (`hyde_expansion`) to maximize vector retrieval recall.\n\n"
            f"{history_context}"
            f"User Question: {query}\n"
        )

        cfg = (
            genai_types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=PlanDecomposition,
                temperature=0.1,
            )
            if genai_types
            else None
        )
        raw_text = generate_content_with_cascade(prompt, config=cfg, context_label="Planner")
        if raw_text:
            try:
                parsed = json.loads(strip_json_fences(raw_text))
                return {
                    "is_quantitative": bool(parsed.get("is_quantitative", False)) and is_strictly_quant,
                    "is_document_summary": False,
                    "sub_tasks": parsed.get("sub_tasks", [query]) or [query],
                    "hyde_expansion": parsed.get("hyde_expansion", query) or query,
                }
            except Exception as e:
                logger.warning(f"Planner JSON parse notice: {e}")

        return {
            "is_quantitative": is_strictly_quant,
            "is_document_summary": False,
            "sub_tasks": [query],
            "hyde_expansion": query,
        }
