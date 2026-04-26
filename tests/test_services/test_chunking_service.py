import pytest
from llama_index.core import Document

from backend.models.pipeline import ChunkingConfig
from backend.services.chunking_service import chunk_documents, get_node_parser


SAMPLE_TEXT = "The quick brown fox jumps over the lazy dog. " * 100


@pytest.fixture
def sample_documents():
    return [Document(text=SAMPLE_TEXT)]


def test_sentence_chunking_returns_nodes(sample_documents):
    config = ChunkingConfig(strategy="sentence", chunk_size=128, chunk_overlap=20)
    nodes = chunk_documents(sample_documents, config)
    assert len(nodes) > 1
    for node in nodes:
        assert node.get_content()


def test_fixed_size_chunking(sample_documents):
    config = ChunkingConfig(strategy="fixed_size", chunk_size=64, chunk_overlap=10)
    nodes = chunk_documents(sample_documents, config)
    assert len(nodes) >= 1


def test_token_chunking(sample_documents):
    config = ChunkingConfig(strategy="token", chunk_size=64, chunk_overlap=10)
    nodes = chunk_documents(sample_documents, config)
    assert len(nodes) >= 1


def test_hierarchical_chunking(sample_documents):
    config = ChunkingConfig(strategy="hierarchical", chunk_size=128)
    nodes = chunk_documents(sample_documents, config)
    assert len(nodes) >= 1


def test_unsupported_strategy_raises():
    from backend.core.exceptions import UnsupportedChunkingStrategyError

    config = ChunkingConfig.model_construct(strategy="nonexistent")  # type: ignore
    with pytest.raises(UnsupportedChunkingStrategyError):
        get_node_parser(config)
