import uuid
from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field

ChunkingStrategy = Literal["fixed_size", "sentence", "semantic", "token", "hierarchical"]

EmbeddingModel = Literal[
    "openai/text-embedding-3-small",
    "openai/text-embedding-3-large",
    "huggingface/BAAI/bge-small-en-v1.5",
    "huggingface/BAAI/bge-large-en-v1.5",
    "huggingface/sentence-transformers/all-MiniLM-L6-v2",
    "cohere/embed-english-v3.0",
]

RerankerStrategy = Literal["none", "cohere", "flag_embedding", "llm"]

RetrievalMode = Literal["similarity", "mmr"]


class ChunkingConfig(BaseModel):
    strategy: ChunkingStrategy = "sentence"
    chunk_size: int = Field(default=512, ge=64, le=4096)
    chunk_overlap: int = Field(default=50, ge=0, le=512)


class RetrievalConfig(BaseModel):
    mode: RetrievalMode = "similarity"
    top_k: int = Field(default=5, ge=1, le=20)
    similarity_cutoff: float = Field(default=0.0, ge=0.0, le=1.0)


class RerankerConfig(BaseModel):
    strategy: RerankerStrategy = "none"
    top_n: int = Field(default=3, ge=1, le=20)
    model_name: Optional[str] = None


class PipelineConfigCreate(BaseModel):
    name: str
    description: Optional[str] = None
    embedding_model: EmbeddingModel = "huggingface/BAAI/bge-small-en-v1.5"
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    reranker: RerankerConfig = Field(default_factory=RerankerConfig)
    llm_model: str = "gpt-4o-mini"


class PipelineConfig(PipelineConfigCreate):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    created_at: datetime = Field(default_factory=datetime.utcnow)


class PipelineListResponse(BaseModel):
    pipelines: list[PipelineConfig]
    total: int
