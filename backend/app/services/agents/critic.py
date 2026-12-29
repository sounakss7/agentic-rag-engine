"""
NexusRAG Self-Reflection & Citation Verification Critic.
Validates bracket citation indices programmatically and inspects synthesized answers
for ungrounded claims or numerical discrepancies.
"""

import json
import re
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field

from backend.app.core.llm import (
    genai_types,
    generate_content_with_cascade,
    get_genai_client,
    strip_json_fences,
)
from backend.app.core.logging import logger


class CriticReport(BaseModel):
    is_grounded: bool = Field(description="True if every claim in the answer is supported by the context")
    citations_present: bool = Field(description="True if numerical bracket citations [1], [2] are used correctly")
    critic_score: float = Field(description="Confidence score between 0.0 and 1.0")
    feedback: str = Field(description="Constructive notes on ungrounded claims or required improvements")


class CitationVerificationCritic:
    """Critic Agent validating citation indices, factual alignment, and sandbox math consistency."""

    @staticmethod
    def validate_citations(draft_answer: str, num_sources: int) -> Tuple[bool, str]:
        """
        Programmatically checks that numerical citations [1], [2] exist when sources are present
        and never reference out-of-range source indices.
        """
        if num_sources <= 0:
            return True, "No external sources to cite."

        found_indices = [int(m) for m in re.findall(r"\[(\d+)\]", draft_answer)]
        if not found_indices:
            return False, f"Missing numerical bracket citations (expected indices in 1..{num_sources})."

        invalid = sorted({idx for idx in found_indices if idx < 1 or idx > num_sources})
        if invalid:
            return False, f"Invalid out-of-range citation indices {invalid}; valid range is 1..{num_sources}."

        return True, f"Valid citations {sorted(set(found_indices))} within 1..{num_sources}."

    def review_answer(
        self,
        query: str,
        draft_answer: str,
        context_chunks: List[Dict[str, Any]],
        code_result: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Reviews draft generation against retrieved context, citation indices, and code execution logs."""
        if not draft_answer or not context_chunks:
            return {
                "critic_passed": True,
                "critic_score": 0.5,
                "critic_feedback": "No retrieved context to verify against.",
            }

        citations_valid, citation_msg = self.validate_citations(draft_answer, len(context_chunks))
        if not citations_valid:
            return {
                "critic_passed": False,
                "critic_score": 0.45,
                "critic_feedback": citation_msg,
            }

        if get_genai_client() and genai_types is not None:
            ctx_summary = "\n\n".join([
                f"[{idx + 1}] Source: {c.get('metadata', {}).get('source', 'doc')} | Page {c.get('metadata', {}).get('page', 1)}\n"
                f"{c.get('parent_content') or c.get('content')}"
                for idx, c in enumerate(context_chunks)
            ])
            code_note = f"\nPython Sandbox Execution Output:\n{code_result}\n" if code_result else ""

            prompt = (
                "You are an adversarial AI Fact-Checking Critic.\n"
                "Verify whether the Draft Answer is strictly grounded in the provided Source Context and Code Execution:\n"
                "1. Flag any claims or numbers NOT supported by context as hallucinated.\n"
                "2. Verify that numerical citations [1], [2] correspond accurately to sources.\n"
                "3. If code execution was performed, verify that calculated numbers match.\n\n"
                f"User Question: {query}\n\n"
                f"Source Context:\n{ctx_summary[:3500]}\n"
                f"{code_note}\n"
                f"Draft Answer:\n{draft_answer}\n"
            )
            cfg = genai_types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=CriticReport,
            )
            raw_text = generate_content_with_cascade(prompt, config=cfg, context_label="Critic")
            if raw_text:
                try:
                    parsed = json.loads(strip_json_fences(raw_text))
                    is_grounded = bool(parsed.get("is_grounded", True))
                    cites_ok = bool(parsed.get("citations_present", True))
                    score = float(parsed.get("critic_score", 0.85))
                    return {
                        "critic_passed": is_grounded and cites_ok and score >= 0.70,
                        "critic_score": score,
                        "critic_feedback": parsed.get("feedback", "Verified grounded response."),
                    }
                except Exception as e:
                    logger.warning(f"Critic JSON parse notice: {e}")

        return {
            "critic_passed": citations_valid,
            "critic_score": 0.80,
            "critic_feedback": citation_msg,
        }
