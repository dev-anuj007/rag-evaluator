"""Comparison and aggregated results endpoints."""

from fastapi import APIRouter, Depends, HTTPException

from backend.api.dependencies import results_repo_dep, pipeline_service_dep
from backend.models.evaluation import ComparisonRequest
from backend.repositories.results_repo import ResultsRepository
from backend.services.pipeline_service import PipelineService

router = APIRouter()


@router.post("/compare")
def compare_evaluations(
    request: ComparisonRequest,
    repo: ResultsRepository = Depends(results_repo_dep),
    pipe_svc: PipelineService = Depends(pipeline_service_dep),
):
    if len(request.evaluation_ids) < 2:
        raise HTTPException(status_code=422, detail="Provide at least 2 evaluation IDs to compare.")

    rows = []
    for eval_id in request.evaluation_ids:
        evaluation = repo.get_evaluation(eval_id)
        run = repo.get_run(evaluation.run_id)

        try:
            pipeline = pipe_svc.get(run.pipeline_config_id)
            pipeline_name = pipeline.name
            embedding_model = pipeline.embedding_model
            chunking_strategy = pipeline.chunking.strategy
            reranker = pipeline.reranker.strategy
        except Exception:
            pipeline_name = run.pipeline_config_id
            embedding_model = "unknown"
            chunking_strategy = "unknown"
            reranker = "unknown"

        rows.append(
            {
                "evaluation_id": eval_id,
                "run_id": run.id,
                "query": run.query,
                "pipeline_name": pipeline_name,
                "embedding_model": embedding_model,
                "chunking_strategy": chunking_strategy,
                "reranker": reranker,
                "latency_ms": run.latency_ms,
                "metrics": evaluation.metrics.model_dump(),
                "average_score": evaluation.metrics.average(),
                "created_at": evaluation.created_at.isoformat(),
            }
        )

    rows.sort(key=lambda r: r["average_score"], reverse=True)
    return {"comparison": rows, "total": len(rows)}


@router.get("/summary")
def results_summary(
    repo: ResultsRepository = Depends(results_repo_dep),
):
    runs = repo.list_runs()
    evals = repo.list_evaluations()

    completed_runs = [r for r in runs if r.status == "completed"]
    completed_evals = [e for e in evals if e.status == "completed"]

    avg_scores = []
    for e in completed_evals:
        score = e.metrics.average()
        if score > 0:
            avg_scores.append(score)

    return {
        "total_runs": len(runs),
        "completed_runs": len(completed_runs),
        "total_evaluations": len(evals),
        "completed_evaluations": len(completed_evals),
        "average_score_across_all": sum(avg_scores) / len(avg_scores) if avg_scores else None,
        "best_score": max(avg_scores) if avg_scores else None,
    }
