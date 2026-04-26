from typing import Optional

from llama_index.core.postprocessor.types import BaseNodePostprocessor
from loguru import logger

from backend.config import settings
from backend.models.pipeline import RerankerConfig


def get_reranker(config: RerankerConfig) -> Optional[BaseNodePostprocessor]:
    strategy = config.strategy

    if strategy == "none":
        return None

    if strategy == "cohere":
        from llama_index.postprocessor.cohere_rerank import CohereRerank

        model = config.model_name or "rerank-english-v3.0"
        logger.info(f"Using Cohere reranker: {model}")
        return CohereRerank(
            api_key=settings.cohere_api_key,
            top_n=config.top_n,
            model=model,
        )

    if strategy == "flag_embedding":
        from llama_index.postprocessor.flag_embedding_reranker import FlagEmbeddingReranker

        model = config.model_name or "BAAI/bge-reranker-base"
        logger.info(f"Using FlagEmbedding reranker: {model}")
        return FlagEmbeddingReranker(
            model=model,
            top_n=config.top_n,
        )

    if strategy == "llm":
        from llama_index.core.postprocessor import LLMRerank
        from llama_index.llms.openai import OpenAI

        logger.info("Using LLM reranker")
        return LLMRerank(
            llm=OpenAI(model=settings.openai_model, api_key=settings.openai_api_key),
            top_n=config.top_n,
            choice_batch_size=10,
        )

    logger.warning(f"Unknown reranker strategy '{strategy}', skipping reranking")
    return None


AVAILABLE_RERANKERS: list[dict] = [
    {"id": "none", "name": "None (no reranking)", "requires_api_key": False},
    {"id": "flag_embedding", "name": "BGE Cross-Encoder (local)", "requires_api_key": False},
    {"id": "cohere", "name": "Cohere Rerank", "requires_api_key": True},
    {"id": "llm", "name": "LLM Reranker (OpenAI)", "requires_api_key": True},
]
