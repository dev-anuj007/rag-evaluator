import uuid
from datetime import datetime

from pydantic import BaseModel, Field


class DocumentInfo(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    filename: str
    content_type: str
    size_bytes: int
    created_at: datetime = Field(default_factory=datetime.utcnow)
    path: str


class DocumentResponse(DocumentInfo):
    pass


class DocumentListResponse(BaseModel):
    documents: list[DocumentResponse]
    total: int
