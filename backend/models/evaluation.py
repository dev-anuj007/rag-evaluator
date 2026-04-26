import uuid
from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field

SUPPORTED_METRICS = [
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
    "answer_correctness",
    "answer_similarity",
]


class RAGASMetrics(BaseModel):
    faithfulness: Optional[float] = None
    answer_relevancy: Optional[float] = None
    context_precision: Optional[float] = None
    context_recall: Optional[float] = None
    answer_correctness: Optional[float] = None
    answer_similarity: Optional[float] = None

    def average(self) -> float:
        values = [v for v in self.model_dump().values() if v is not None]
        return sum(values) / len(values) if values else 0.0


class EvaluationRequest(BaseModel):
    run_id: str
    metrics: list[str] = Field(
        default=["faithfulness", "answer_relevancy", "context_precision"],
        description=f"Subset of: {SUPPORTED_METRICS}",
    )


class EvaluationResult(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    run_id: str
    metrics: RAGASMetrics = Field(default_factory=RAGASMetrics)
    status: Literal["pending", "running", "completed", "failed"] = "pending"
    error: Optional[str] = None
    created_at: datetime = Field(default_factory=datetime.utcnow)


class ComparisonRequest(BaseModel):
    evaluation_ids: list[str]


class EvaluationListResponse(BaseModel):
    evaluations: list[EvaluationResult]
    total: int
