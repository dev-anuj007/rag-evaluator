"""JSON file-based persistence for runs and evaluations."""

import json
from pathlib import Path
from typing import Optional

from backend.config import settings
from backend.core.exceptions import EvaluationNotFoundError, RunNotFoundError
from backend.models.evaluation import EvaluationResult
from backend.models.run import RunResult


class ResultsRepository:
    def __init__(self) -> None:
        self._runs_dir = settings.results_dir / "runs"
        self._evals_dir = settings.results_dir / "evaluations"
        self._runs_dir.mkdir(parents=True, exist_ok=True)
        self._evals_dir.mkdir(parents=True, exist_ok=True)

    # ── Runs ──────────────────────────────────────────────────────────────────

    def save_run(self, run: RunResult) -> None:
        path = self._runs_dir / f"{run.id}.json"
        path.write_text(run.model_dump_json(indent=2), encoding="utf-8")

    def get_run(self, run_id: str) -> RunResult:
        path = self._runs_dir / f"{run_id}.json"
        if not path.exists():
            raise RunNotFoundError(run_id)
        return RunResult.model_validate_json(path.read_text(encoding="utf-8"))

    def list_runs(
        self,
        document_id: Optional[str] = None,
        pipeline_id: Optional[str] = None,
    ) -> list[RunResult]:
        runs = [
            RunResult.model_validate_json(p.read_text(encoding="utf-8"))
            for p in sorted(self._runs_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        ]
        if document_id:
            runs = [r for r in runs if r.document_id == document_id]
        if pipeline_id:
            runs = [r for r in runs if r.pipeline_config_id == pipeline_id]
        return runs

    def delete_run(self, run_id: str) -> None:
        path = self._runs_dir / f"{run_id}.json"
        if not path.exists():
            raise RunNotFoundError(run_id)
        path.unlink()

    # ── Evaluations ───────────────────────────────────────────────────────────

    def save_evaluation(self, evaluation: EvaluationResult) -> None:
        path = self._evals_dir / f"{evaluation.id}.json"
        path.write_text(evaluation.model_dump_json(indent=2), encoding="utf-8")

    def get_evaluation(self, eval_id: str) -> EvaluationResult:
        path = self._evals_dir / f"{eval_id}.json"
        if not path.exists():
            raise EvaluationNotFoundError(eval_id)
        return EvaluationResult.model_validate_json(path.read_text(encoding="utf-8"))

    def list_evaluations(self, run_id: Optional[str] = None) -> list[EvaluationResult]:
        evals = [
            EvaluationResult.model_validate_json(p.read_text(encoding="utf-8"))
            for p in sorted(self._evals_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        ]
        if run_id:
            evals = [e for e in evals if e.run_id == run_id]
        return evals

    def delete_evaluation(self, eval_id: str) -> None:
        path = self._evals_dir / f"{eval_id}.json"
        if not path.exists():
            raise EvaluationNotFoundError(eval_id)
        path.unlink()


_repo: Optional[ResultsRepository] = None


def get_results_repo() -> ResultsRepository:
    global _repo
    if _repo is None:
        _repo = ResultsRepository()
    return _repo
