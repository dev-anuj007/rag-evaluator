"""CRUD operations for pipeline configurations (JSON file-backed)."""

import json
from typing import Optional

from backend.config import settings
from backend.core.exceptions import PipelineNotFoundError
from backend.models.pipeline import PipelineConfig, PipelineConfigCreate
from loguru import logger


class PipelineService:
    def __init__(self) -> None:
        settings.ensure_dirs()

    @property
    def _dir(self):
        return settings.pipelines_dir

    def create(self, data: PipelineConfigCreate) -> PipelineConfig:
        config = PipelineConfig(**data.model_dump())
        self._save(config)
        logger.info(f"Created pipeline config '{config.name}' ({config.id})")
        return config

    def list_pipelines(self) -> list[PipelineConfig]:
        return [
            PipelineConfig.model_validate_json(p.read_text(encoding="utf-8"))
            for p in sorted(self._dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        ]

    def get(self, pipeline_id: str) -> PipelineConfig:
        path = self._dir / f"{pipeline_id}.json"
        if not path.exists():
            raise PipelineNotFoundError(pipeline_id)
        return PipelineConfig.model_validate_json(path.read_text(encoding="utf-8"))

    def delete(self, pipeline_id: str) -> None:
        path = self._dir / f"{pipeline_id}.json"
        if not path.exists():
            raise PipelineNotFoundError(pipeline_id)
        path.unlink()
        logger.info(f"Deleted pipeline config {pipeline_id}")

    def _save(self, config: PipelineConfig) -> None:
        path = self._dir / f"{config.id}.json"
        path.write_text(config.model_dump_json(indent=2), encoding="utf-8")


_service: Optional[PipelineService] = None


def get_pipeline_service() -> PipelineService:
    global _service
    if _service is None:
        _service = PipelineService()
    return _service
