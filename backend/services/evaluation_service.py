"""RAGAS-powered evaluation of RAG run results."""

import math
import os
from typing import Optional

from loguru import logger
from dotenv import load_dotenv
load_dotenv()
from backend.config import settings
from backend.core.exceptions import EvaluationError
from backend.models.evaluation import EvaluationResult, RAGASMetrics, SUPPORTED_METRICS
from backend.models.run import RunResult


def _ensure_openai_env() -> None:
    """RAGAS reads OPENAI_API_KEY directly from os.environ — make sure it's there."""
    if settings.openai_api_key and not os.environ.get("OPENAI_API_KEY"):
        os.environ["OPENAI_API_KEY"] = settings.openai_api_key


def _build_ragas_dataset(run: RunResult):
    from datasets import Dataset

    contexts = [chunk.text for chunk in run.retrieved_chunks]
    data: dict = {
        "question": [run.query],
        "answer": [run.response],
        "contexts": [contexts],
    }
    if run.ground_truth:
        data["ground_truth"] = [run.ground_truth]
    return Dataset.from_dict(data)


def _resolve_metrics(metric_names: list[str]):
    from ragas.metrics import (
        answer_correctness,
        answer_relevancy,
        answer_similarity,
        context_precision,
        context_recall,
        faithfulness,
    )

    metric_map = {
        "faithfulness": faithfulness,
        "answer_relevancy": answer_relevancy,
        "context_precision": context_precision,
        "context_recall": context_recall,
        "answer_correctness": answer_correctness,
        "answer_similarity": answer_similarity,
    }

    unknown = set(metric_names) - set(metric_map)
    if unknown:
        raise EvaluationError(f"Unknown metrics: {unknown}. Supported: {SUPPORTED_METRICS}")

    requires_gt = {"context_recall", "answer_correctness", "answer_similarity"}
    return [metric_map[m] for m in metric_names], requires_gt & set(metric_names)


def _safe_score(value) -> Optional[float]:
    """Return None for NaN/None, otherwise a float — NaN serialises to JSON null."""
    if value is None:
        return None
    try:
        f = float(value)
        return None if math.isnan(f) else f
    except (TypeError, ValueError):
        return None


def _extract_scores(ragas_result) -> dict[str, Optional[float]]:
    """
    Extract metric scores from a RAGAS result object.
    RAGAS >=0.1 stores mean scores as dict keys; also falls back to to_pandas().
    """
    scores: dict[str, Optional[float]] = {}

    # Primary: dict-like access (works in RAGAS 0.1.x)
    try:
        raw = dict(ragas_result)
        logger.debug(f"Raw RAGAS result dict: {raw}")
        for k, v in raw.items():
            scores[k] = _safe_score(v)
    except Exception as e:
        logger.warning(f"dict(ragas_result) failed: {e}")

    # Fallback: to_pandas mean (handles RAGAS 0.2.x and NaN rows)
    if not any(v is not None for v in scores.values()):
        try:
            df = ragas_result.to_pandas()
            logger.debug(f"RAGAS DataFrame:\n{df.to_string()}")
            numeric_df = df.select_dtypes(include="number")
            for col in numeric_df.columns:
                scores[col] = _safe_score(numeric_df[col].mean())
        except Exception as e:
            logger.warning(f"ragas_result.to_pandas() failed: {e}")

    logger.info(f"Extracted RAGAS scores: {scores}")
    return scores


def evaluate_run(run: RunResult, metric_names: list[str]) -> EvaluationResult:
    result = EvaluationResult(run_id=run.id, status="running")

    if not run.response:
        result.status = "failed"
        result.error = "Run has no response to evaluate."
        return result

    metrics, gt_required = _resolve_metrics(metric_names)

    if gt_required and not run.ground_truth:
        result.status = "failed"
        result.error = (
            f"Metrics {gt_required} require 'ground_truth' but none was provided in the run."
        )
        return result

    try:
        _ensure_openai_env()

        from ragas import evaluate

        dataset = _build_ragas_dataset(run)
        logger.info(f"Starting RAGAS evaluation for run {run.id} with metrics {metric_names}")
        ragas_result = evaluate(dataset, metrics=metrics)

        scores = _extract_scores(ragas_result)

        if not any(v is not None for v in scores.values()):
            result.status = "failed"
            result.error = (
                "RAGAS returned no scores. "
                "Verify OPENAI_API_KEY is set and the run has a non-empty response and context."
            )
            return result

        result.metrics = RAGASMetrics(
            faithfulness=scores.get("faithfulness"),
            answer_relevancy=scores.get("answer_relevancy"),
            context_precision=scores.get("context_precision"),
            context_recall=scores.get("context_recall"),
            answer_correctness=scores.get("answer_correctness"),
            answer_similarity=scores.get("answer_similarity"),
        )
        result.status = "completed"
        logger.info(f"Evaluation {result.id} completed. avg={result.metrics.average():.3f}")

    except EvaluationError:
        raise
    except Exception as exc:
        result.status = "failed"
        result.error = str(exc)
        logger.exception(f"Evaluation {result.id} failed")

    return result
