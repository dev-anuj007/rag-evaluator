from fastapi import APIRouter, Depends, UploadFile, File, HTTPException

from backend.api.dependencies import document_service_dep
from backend.models.document import DocumentListResponse, DocumentResponse
from backend.services.document_service import DocumentService

router = APIRouter()

ALLOWED_CONTENT_TYPES = {
    "application/pdf",
    "text/plain",
    "text/markdown",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}


@router.post("/upload", response_model=DocumentResponse, status_code=201)
async def upload_document(
    file: UploadFile = File(...),
    svc: DocumentService = Depends(document_service_dep),
):
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type '{file.content_type}'. Allowed: {ALLOWED_CONTENT_TYPES}",
        )
    return await svc.upload(file)


@router.get("/", response_model=DocumentListResponse)
def list_documents(svc: DocumentService = Depends(document_service_dep)):
    docs = svc.list_documents()
    return DocumentListResponse(documents=docs, total=len(docs))


@router.get("/{document_id}", response_model=DocumentResponse)
def get_document(document_id: str, svc: DocumentService = Depends(document_service_dep)):
    return svc.get_document(document_id)


@router.delete("/{document_id}", status_code=204)
def delete_document(document_id: str, svc: DocumentService = Depends(document_service_dep)):
    svc.delete_document(document_id)
