from typing import Optional

from llama_index.core import Document
from llama_index.core.node_parser import (
    HierarchicalNodeParser,
    SentenceSplitter,
    TokenTextSplitter,
)
from llama_index.core.node_parser.interface import NodeParser
from llama_index.core.schema import BaseNode
from loguru import logger

from backend.core.exceptions import UnsupportedChunkingStrategyError
from backend.models.pipeline import ChunkingConfig


def get_node_parser(config: ChunkingConfig, embed_model=None) -> NodeParser:
    strategy = config.strategy

    if strategy == "fixed_size":
        return SentenceSplitter(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            paragraph_separator="\n\n",
        )

    if strategy == "sentence":
        return SentenceSplitter(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
        )

    if strategy == "semantic":
        # SemanticSplitterNodeParser requires an embed model at construction time
        try:
            from llama_index.core.node_parser import SemanticSplitterNodeParser

            if embed_model is None:
                logger.warning("No embed_model provided for semantic chunking; falling back to sentence splitter")
                return SentenceSplitter(chunk_size=config.chunk_size, chunk_overlap=config.chunk_overlap)
            return SemanticSplitterNodeParser(
                embed_model=embed_model,
                breakpoint_percentile_threshold=95,
            )
        except ImportError:
            logger.warning("SemanticSplitterNodeParser unavailable; falling back to sentence splitter")
            return SentenceSplitter(chunk_size=config.chunk_size, chunk_overlap=config.chunk_overlap)

    if strategy == "token":
        return TokenTextSplitter(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
        )

    if strategy == "hierarchical":
        return HierarchicalNodeParser.from_defaults(
            chunk_sizes=[
                config.chunk_size * 4,
                config.chunk_size * 2,
                config.chunk_size,
            ]
        )

    raise UnsupportedChunkingStrategyError(strategy)


def chunk_documents(
    documents: list[Document],
    config: ChunkingConfig,
    embed_model=None,
) -> list[BaseNode]:
    parser = get_node_parser(config, embed_model=embed_model)
    nodes = parser.get_nodes_from_documents(documents)
    logger.info(f"Chunked {len(documents)} document(s) into {len(nodes)} nodes using '{config.strategy}'")
    return nodes
