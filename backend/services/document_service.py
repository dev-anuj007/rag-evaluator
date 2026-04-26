import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional

import aiofiles
from fastapi import UploadFile
from loguru import logger

from backend.config import settings
from backend.core.exceptions import DocumentNotFoundError
from backend.models.document import DocumentInfo, DocumentResponse


class DocumentService:
    def __init__(self) -> None:
        self._meta_dir = settings.uploads_dir / "meta"
        self._files_dir = settings.uploads_dir / "files"
        self._meta_dir.mkdir(parents=True, exist_ok=True)
        self._files_dir.mkdir(parents=True, exist_ok=True)

    async def upload(self, file: UploadFile) -> DocumentResponse:
        doc_id = str(uuid.uuid4())
        dest_path = self._files_dir / f"{doc_id}_{file.filename}"

        async with aiofiles.open(dest_path, "wb") as out:
            content = await file.read()
            await out.write(content)

        info = DocumentInfo(
            id=doc_id,
            filename=file.filename or "unknown",
            content_type=file.content_type or "application/octet-stream",
            size_bytes=len(content),
            path=str(dest_path),
            created_at=datetime.utcnow(),
        )
        self._save_meta(info)
        logger.info(f"Uploaded document {doc_id}: {file.filename} ({len(content)} bytes)")
        return DocumentResponse.model_validate(info.model_dump())

    def list_documents(self) -> list[DocumentResponse]:
        return [
            DocumentResponse.model_validate_json(p.read_text(encoding="utf-8"))
            for p in sorted(self._meta_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        ]

    def get_document(self, document_id: str) -> DocumentResponse:
        path = self._meta_dir / f"{document_id}.json"
        if not path.exists():
            raise DocumentNotFoundError(document_id)
        return DocumentResponse.model_validate_json(path.read_text(encoding="utf-8"))

    def delete_document(self, document_id: str) -> None:
        doc = self.get_document(document_id)
        file_path = Path(doc.path)
        if file_path.exists():
            file_path.unlink()
        meta_path = self._meta_dir / f"{document_id}.json"
        meta_path.unlink()
        logger.info(f"Deleted document {document_id}")

    def get_file_path(self, document_id: str) -> Path:
        doc = self.get_document(document_id)
        return Path(doc.path)

    def _save_meta(self, info: DocumentInfo) -> None:
        path = self._meta_dir / f"{info.id}.json"
        path.write_text(info.model_dump_json(indent=2), encoding="utf-8")


_service: Optional[DocumentService] = None


def get_document_service() -> DocumentService:
    global _service
    if _service is None:
        _service = DocumentService()
    return _service
