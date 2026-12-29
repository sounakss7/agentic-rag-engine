"""
NexusRAG Final Context Fusion & Answer Synthesizer.
Synthesizes verified answers incorporating tabular code outputs, Graph facts, and numerical citations.
"""

from typing import Any, Dict, List, Optional, Tuple

from backend.app.core.llm import (
    generate_content_with_cascade,
    get_genai_client,
    stream_content_with_cascade,
)


class AnswerSynthesizer:
    """Synthesizes factual, cited responses from multi-source research assets."""

    @staticmethod
    def _build_synthesis_inputs(
        query: str,
        chat_history: List[Dict[str, Any]],
        context_chunks: List[Dict[str, Any]],
        graph_facts: List[Dict[str, Any]],
        code_result: Optional[str],
        critic_feedback: Optional[str],
    ) -> Tuple[str, List[str], List[Dict[str, Any]], float]:
        citations = []
        context_blocks = []
        total_score = 0.0

        for idx, doc in enumerate(context_chunks):
            src = doc.get("metadata", {}).get("source", f"Document-{idx + 1}")
            page = doc.get("metadata", {}).get("page", 1)
            content = doc.get("parent_content") or doc.get("content", "")
            context_blocks.append(f"--- [Source {idx + 1}: {src} (Page {page})] ---\n{content}\n")
            citations.append({
                "citation_index": idx + 1,
                "source": src,
                "page": page,
                "snippet": content[:300],
                "url": doc.get("metadata", {}).get("url", ""),
            })
            total_score += doc.get("relevance_score", 0.8)

        graph_str = ""
        if graph_facts:
            graph_lines = [f"- {gf['content']}" for gf in graph_facts]
            graph_str = "\n[Knowledge Graph Relational Context]:\n" + "\n".join(graph_lines) + "\n\n"

        code_str = f"\n[Deterministic Python Sandbox Calculation Results]:\n{code_result}\n\n" if code_result else ""

        history_str = ""
        if chat_history:
            turns = chat_history[-3:]
            history_str = "Prior Dialogue:\n" + "\n".join(
                f"{m.get('role', 'user').title()}: {m.get('content', '')}" for m in turns
            ) + "\n\n"

        refinement_note = f"\nCRITIC FEEDBACK TO ADDRESS:\n{critic_feedback}\n" if critic_feedback else ""
        confidence = round(total_score / max(1, len(context_chunks)), 2) if context_chunks else 0.0

        prompt = (
            "You are NexusRAG, an enterprise principal research intelligence system.\n"
            "Provide a comprehensive, authoritative, and strictly grounded answer to the user's question.\n"
            "Requirements:\n"
            "1. Cite sources with explicit numerical brackets matching context chunks, e.g. [1], [2].\n"
            "2. Only cite source indices that exist in the provided Context Chunks.\n"
            "3. If Python sandbox calculation results are provided, cite the exact numbers from the sandbox.\n"
            "4. If tables or financial metrics are present, preserve clean formatting.\n"
            "5. Do NOT invent claims outside the context.\n\n"
            f"{history_str}"
            f"User Question: {query}\n\n"
            f"Context Chunks:\n{''.join(context_blocks)}\n"
            f"{graph_str}"
            f"{code_str}"
            f"{refinement_note}"
            "Comprehensive Answer:"
        )
        return prompt, context_blocks, citations, confidence

    def synthesize_response(
        self,
        query: str,
        chat_history: List[Dict[str, Any]],
        context_chunks: List[Dict[str, Any]],
        graph_facts: List[Dict[str, Any]],
        code_result: Optional[str] = None,
        critic_feedback: Optional[str] = None,
    ) -> Tuple[str, List[Dict[str, Any]], float]:
        """Synthesizes grounded final answer with citations and confidence metrics."""
        prompt, context_blocks, citations, confidence = self._build_synthesis_inputs(
            query, chat_history, context_chunks, graph_facts, code_result, critic_feedback
        )

        if not context_blocks:
            return (
                f"No verified information regarding '{query}' was found in the indexed documents or external fallback. "
                "Please verify your query or upload relevant reference files.",
                [],
                0.0,
            )

        if get_genai_client():
            answer = generate_content_with_cascade(prompt, context_label="Synthesizer")
            if answer:
                return answer, citations, confidence

        fallback_text = (
            f"### Synthesized Answer for: {query}\n\n"
            "Based on retrieved documentation:\n\n"
            + "".join(f"[Source {i + 1}] {b}" for i, b in enumerate(context_blocks[:2]))
            + (f"\n\n**Calculations:**\n```\n{code_result}\n```\n" if code_result else "")
        )
        return fallback_text, citations, confidence

    def stream_synthesize_response(
        self,
        query: str,
        chat_history: List[Dict[str, Any]],
        context_chunks: List[Dict[str, Any]],
        graph_facts: List[Dict[str, Any]],
        code_result: Optional[str] = None,
        critic_feedback: Optional[str] = None,
    ) -> Tuple[Any, List[Dict[str, Any]], float]:
        """Generates real-time token stream from Gemini streaming API."""
        prompt, context_blocks, citations, confidence = self._build_synthesis_inputs(
            query, chat_history, context_chunks, graph_facts, code_result, critic_feedback
        )

        if not context_blocks:
            def empty_gen():
                yield (
                    f"No verified information regarding '{query}' was found in the indexed documents "
                    "or external fallback. Please upload relevant reference files."
                )
            return empty_gen(), [], 0.0

        def token_stream_generator():
            emitted = False
            for token in stream_content_with_cascade(prompt, context_label="StreamSynthesizer"):
                emitted = True
                yield token
            if not emitted:
                yield f"### Synthesized Answer for: {query}\n\n"
                for idx, b in enumerate(context_blocks[:2]):
                    yield f"[{idx + 1}] {b}"
                if code_result:
                    yield f"\n\n**Calculations:**\n```\n{code_result}\n```\n"

        return token_stream_generator(), citations, confidence
