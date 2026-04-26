import uuid
from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field


class RetrievedChunk(BaseModel):
    text: str
    score: float
    metadata: dict = Field(default_factory=dict)
    node_id: str = ""


class RunRequest(BaseModel):
    document_id: str
    pipeline_config_id: str
    query: str
    ground_truth: Optional[str] = None


class RunResult(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    document_id: str
    pipeline_config_id: str
    query: str
    ground_truth: Optional[str] = None
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    response: str = ""
    latency_ms: float = 0.0
    status: Literal["pending", "running", "completed", "failed"] = "pending"
    error: Optional[str] = None
    created_at: datetime = Field(default_factory=datetime.utcnow)


class RunListResponse(BaseModel):
    runs: list[RunResult]
    total: int
