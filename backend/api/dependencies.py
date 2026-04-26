from fastapi import Depends

from backend.repositories.results_repo import ResultsRepository, get_results_repo
from backend.repositories.vector_store_repo import VectorStoreRepository, get_vector_store_repo
from backend.services.document_service import DocumentService, get_document_service
from backend.services.pipeline_service import PipelineService, get_pipeline_service


def document_service_dep() -> DocumentService:
    return get_document_service()


def pipeline_service_dep() -> PipelineService:
    return get_pipeline_service()


def results_repo_dep() -> ResultsRepository:
    return get_results_repo()


def vector_store_repo_dep() -> VectorStoreRepository:
    return get_vector_store_repo()
