"""
Evaluation and benchmarking endpoints (RAGAS Faithfulness, Precision, F1).
"""

from typing import List

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from backend.app.core.container import ServiceContainer, get_container

router = APIRouter()


class EvaluateRequest(BaseModel):
    query: str = Field(description="Question evaluated")
    generation: str = Field(description="Generated answer text")
    contexts: List[str] = Field(default_factory=list, description="Retrieved context passages")


class EvaluateResponse(BaseModel):
    faithfulness: float
    context_precision: float
    ragas_score: float


@router.post("/evaluate", response_model=EvaluateResponse)
def evaluate_generation(
    request: EvaluateRequest,
    container: ServiceContainer = Depends(get_container),
):
    """Evaluates answer faithfulness, context precision, and harmonic RAGAS F1 score."""
    res = container.evaluator.evaluate_response(
        query=request.query,
        generation=request.generation,
        contexts=request.contexts,
    )
    return EvaluateResponse(**res)
