from fastapi import APIRouter, Depends, BackgroundTasks
from typing import Optional

from backend.api.dependencies import (
    document_service_dep,
    pipeline_service_dep,
    results_repo_dep,
)
from backend.models.run import RunListResponse, RunRequest, RunResult
from backend.repositories.results_repo import ResultsRepository
from backend.services.document_service import DocumentService
from backend.services.generation_service import run_query
from backend.services.pipeline_service import PipelineService

router = APIRouter()


def _execute_run(request: RunRequest, result: RunResult, doc_svc: DocumentService, pipe_svc: PipelineService, repo: ResultsRepository):
    pipeline_config = pipe_svc.get(request.pipeline_config_id)
    file_path = doc_svc.get_file_path(request.document_id)
    updated = run_query(request, pipeline_config, file_path)
    updated.id = result.id
    repo.save_run(updated)


@router.post("/", response_model=RunResult, status_code=202)
def create_run(
    request: RunRequest,
    background_tasks: BackgroundTasks,
    doc_svc: DocumentService = Depends(document_service_dep),
    pipe_svc: PipelineService = Depends(pipeline_service_dep),
    repo: ResultsRepository = Depends(results_repo_dep),
):
    # Validate both exist before queuing
    doc_svc.get_document(request.document_id)
    pipe_svc.get(request.pipeline_config_id)

    result = RunResult(
        document_id=request.document_id,
        pipeline_config_id=request.pipeline_config_id,
        query=request.query,
        ground_truth=request.ground_truth,
        status="pending",
    )
    repo.save_run(result)

    background_tasks.add_task(_execute_run, request, result, doc_svc, pipe_svc, repo)
    return result


@router.get("/", response_model=RunListResponse)
def list_runs(
    document_id: Optional[str] = None,
    pipeline_id: Optional[str] = None,
    repo: ResultsRepository = Depends(results_repo_dep),
):
    runs = repo.list_runs(document_id=document_id, pipeline_id=pipeline_id)
    return RunListResponse(runs=runs, total=len(runs))


@router.get("/{run_id}", response_model=RunResult)
def get_run(run_id: str, repo: ResultsRepository = Depends(results_repo_dep)):
    return repo.get_run(run_id)


@router.delete("/{run_id}", status_code=204)
def delete_run(run_id: str, repo: ResultsRepository = Depends(results_repo_dep)):
    repo.delete_run(run_id)
