"""Builds a LlamaIndex query engine and executes RAG queries."""

import time
from typing import Optional

from llama_index.core import Settings
from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.response_synthesizers import get_response_synthesizer
from llama_index.core.vector_stores.types import VectorStoreQueryMode
from llama_index.core.retrievers import VectorIndexRetriever
from loguru import logger

from backend.config import settings as app_settings
from backend.models.pipeline import PipelineConfig, RetrievalConfig
from backend.models.run import RetrievedChunk, RunResult, RunRequest
from backend.services.embedding_service import get_cached_embed_model
from backend.services.indexing_service import build_index, load_index
from backend.services.reranker_service import get_reranker


def _configure_llm(llm_model: str) -> None:
    from llama_index.llms.openai import OpenAI

    Settings.llm = OpenAI(model=llm_model, api_key=app_settings.openai_api_key)


def _build_retriever(index, config: RetrievalConfig):
    mode_map = {
        "similarity": VectorStoreQueryMode.DEFAULT,
        "mmr": VectorStoreQueryMode.MMR,
    }
    query_mode = mode_map.get(config.mode, VectorStoreQueryMode.DEFAULT)

    retriever = VectorIndexRetriever(
        index=index,
        similarity_top_k=config.top_k,
        vector_store_query_mode=query_mode,
    )
    return retriever


def run_query(
    request: RunRequest,
    pipeline_config: PipelineConfig,
    file_path,
) -> RunResult:
    result = RunResult(
        document_id=request.document_id,
        pipeline_config_id=request.pipeline_config_id,
        query=request.query,
        ground_truth=request.ground_truth,
        status="running",
    )

    try:
        t0 = time.perf_counter()

        embed_model = get_cached_embed_model(pipeline_config.embedding_model)
        _configure_llm(pipeline_config.llm_model)

        collection_name = build_index(
            document_id=request.document_id,
            file_path=file_path,
            pipeline_config=pipeline_config,
        )

        index = load_index(collection_name, embed_model)
        retriever = _build_retriever(index, pipeline_config.retrieval)

        postprocessors: list[BaseNodePostprocessor] = []
        reranker = get_reranker(pipeline_config.reranker)
        if reranker:
            postprocessors.append(reranker)

        query_engine = RetrieverQueryEngine.from_args(
            retriever=retriever,
            node_postprocessors=postprocessors,
            response_synthesizer=get_response_synthesizer(),
        )

        response = query_engine.query(request.query)

        result.response = str(response)
        result.retrieved_chunks = [
            RetrievedChunk(
                text=node.get_content(),
                score=node.score or 0.0,
                metadata=node.metadata,
                node_id=node.node_id,
            )
            for node in response.source_nodes
        ]
        result.latency_ms = (time.perf_counter() - t0) * 1000
        result.status = "completed"
        logger.info(f"Run {result.id} completed in {result.latency_ms:.1f}ms")

    except Exception as exc:
        result.status = "failed"
        result.error = str(exc)
        logger.error(f"Run {result.id} failed: {exc}")

    return result
