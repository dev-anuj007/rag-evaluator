from functools import lru_cache

import chromadb
from chromadb import PersistentClient

from backend.config import settings


@lru_cache(maxsize=1)
def get_chroma_client() -> PersistentClient:
    settings.ensure_dirs()
    return chromadb.PersistentClient(path=str(settings.chroma_dir))


def get_or_create_collection(collection_name: str) -> chromadb.Collection:
    client = get_chroma_client()
    return client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )


def delete_collection(collection_name: str) -> None:
    client = get_chroma_client()
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass


def collection_exists(collection_name: str) -> bool:
    client = get_chroma_client()
    try:
        client.get_collection(collection_name)
        return True
    except Exception:
        return False
