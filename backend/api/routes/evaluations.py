from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException

from backend.api.dependencies import results_repo_dep
from backend.models.evaluation import (
    ComparisonRequest,
    EvaluationListResponse,
    EvaluationRequest,
    EvaluationResult,
)
from backend.repositories.results_repo import ResultsRepository
from backend.services.evaluation_service import evaluate_run

router = APIRouter()


def _execute_evaluation(request: EvaluationRequest, result: EvaluationResult, repo: ResultsRepository):
    try:
        run = repo.get_run(request.run_id)
        updated = evaluate_run(run, request.metrics)
        updated.id = result.id
    except Exception as exc:
        from loguru import logger
        logger.error(f"Evaluation background task failed: {exc}")
        result.status = "failed"
        result.error = str(exc)
        updated = result
    repo.save_evaluation(updated)


@router.post("/", response_model=EvaluationResult, status_code=202)
def create_evaluation(
    request: EvaluationRequest,
    background_tasks: BackgroundTasks,
    repo: ResultsRepository = Depends(results_repo_dep),
):
    run = repo.get_run(request.run_id)
    if run.status != "completed":
        raise HTTPException(status_code=422, detail=f"Run status is '{run.status}'; must be 'completed' to evaluate.")

    result = EvaluationResult(run_id=request.run_id, status="pending")
    repo.save_evaluation(result)

    background_tasks.add_task(_execute_evaluation, request, result, repo)
    return result


@router.get("/", response_model=EvaluationListResponse)
def list_evaluations(
    run_id: str | None = None,
    repo: ResultsRepository = Depends(results_repo_dep),
):
    evals = repo.list_evaluations(run_id=run_id)
    return EvaluationListResponse(evaluations=evals, total=len(evals))


@router.get("/{eval_id}", response_model=EvaluationResult)
def get_evaluation(eval_id: str, repo: ResultsRepository = Depends(results_repo_dep)):
    return repo.get_evaluation(eval_id)


@router.delete("/{eval_id}", status_code=204)
def delete_evaluation(eval_id: str, repo: ResultsRepository = Depends(results_repo_dep)):
    repo.delete_evaluation(eval_id)
