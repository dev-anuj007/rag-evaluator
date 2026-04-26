from functools import lru_cache
from typing import Optional

from llama_index.core.embeddings import BaseEmbedding
from loguru import logger

from backend.config import settings
from backend.core.exceptions import UnsupportedEmbeddingModelError


def get_embed_model(model_name: str) -> BaseEmbedding:
    """
    Resolve an embedding model by its namespaced identifier.

    Format: "<provider>/<model-id>"
    """
    provider, _, model_id = model_name.partition("/")

    if provider == "openai":
        from llama_index.embeddings.openai import OpenAIEmbedding

        return OpenAIEmbedding(model=model_id, api_key=settings.openai_api_key)

    if provider == "huggingface":
        from llama_index.embeddings.huggingface import HuggingFaceEmbedding

        return HuggingFaceEmbedding(model_name=model_id)

    if provider == "cohere":
        from llama_index.embeddings.cohere import CohereEmbedding

        return CohereEmbedding(
            cohere_api_key=settings.cohere_api_key,
            model_name=model_id,
            input_type="search_document",
        )

    raise UnsupportedEmbeddingModelError(model_name)


# Cache loaded models to avoid re-downloading weights on every request.
@lru_cache(maxsize=4)
def get_cached_embed_model(model_name: str) -> BaseEmbedding:
    logger.info(f"Loading embedding model: {model_name}")
    return get_embed_model(model_name)


AVAILABLE_EMBEDDING_MODELS: list[dict] = [
    {
        "id": "huggingface/BAAI/bge-small-en-v1.5",
        "provider": "huggingface",
        "name": "BGE Small (local)",
        "dimensions": 384,
        "requires_api_key": False,
    },
    {
        "id": "huggingface/BAAI/bge-large-en-v1.5",
        "provider": "huggingface",
        "name": "BGE Large (local)",
        "dimensions": 1024,
        "requires_api_key": False,
    },
    {
        "id": "huggingface/sentence-transformers/all-MiniLM-L6-v2",
        "provider": "huggingface",
        "name": "MiniLM-L6-v2 (local)",
        "dimensions": 384,
        "requires_api_key": False,
    },
    {
        "id": "openai/text-embedding-3-small",
        "provider": "openai",
        "name": "OpenAI text-embedding-3-small",
        "dimensions": 1536,
        "requires_api_key": True,
    },
    {
        "id": "openai/text-embedding-3-large",
        "provider": "openai",
        "name": "OpenAI text-embedding-3-large",
        "dimensions": 3072,
        "requires_api_key": True,
    },
    {
        "id": "cohere/embed-english-v3.0",
        "provider": "cohere",
        "name": "Cohere embed-english-v3.0",
        "dimensions": 1024,
        "requires_api_key": True,
    },
]
