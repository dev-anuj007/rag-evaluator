"""Thin wrapper that maps (document_id, pipeline_id) → ChromaDB collection names."""

import hashlib
import json
from pathlib import Path
from typing import Optional

from backend.config import settings


def _collection_name(document_id: str, pipeline_id: str) -> str:
    key = f"{document_id}:{pipeline_id}"
    short = hashlib.md5(key.encode()).hexdigest()[:24]
    return f"idx_{short}"


class VectorStoreRepository:
    """Tracks which ChromaDB collections exist for each (document, pipeline) pair."""

    def __init__(self) -> None:
        self._index_map_path = settings.data_dir / "index_map.json"
        self._map: dict[str, str] = self._load()

    def _load(self) -> dict[str, str]:
        if self._index_map_path.exists():
            return json.loads(self._index_map_path.read_text(encoding="utf-8"))
        return {}

    def _save(self) -> None:
        self._index_map_path.write_text(json.dumps(self._map, indent=2), encoding="utf-8")

    def _key(self, document_id: str, pipeline_id: str) -> str:
        return f"{document_id}::{pipeline_id}"

    def register(self, document_id: str, pipeline_id: str) -> str:
        key = self._key(document_id, pipeline_id)
        if key not in self._map:
            self._map[key] = _collection_name(document_id, pipeline_id)
            self._save()
        return self._map[key]

    def get_collection_name(self, document_id: str, pipeline_id: str) -> Optional[str]:
        return self._map.get(self._key(document_id, pipeline_id))

    def has_index(self, document_id: str, pipeline_id: str) -> bool:
        return self._key(document_id, pipeline_id) in self._map

    def remove(self, document_id: str, pipeline_id: str) -> None:
        key = self._key(document_id, pipeline_id)
        self._map.pop(key, None)
        self._save()

    def list_by_document(self, document_id: str) -> list[tuple[str, str]]:
        """Returns [(pipeline_id, collection_name)] for all indexes of a document."""
        result = []
        for k, v in self._map.items():
            doc_id, pipe_id = k.split("::", 1)
            if doc_id == document_id:
                result.append((pipe_id, v))
        return result


_repo: Optional[VectorStoreRepository] = None


def get_vector_store_repo() -> VectorStoreRepository:
    global _repo
    if _repo is None:
        _repo = VectorStoreRepository()
    return _repo
