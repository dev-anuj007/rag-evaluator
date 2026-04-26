"""Builds and retrieves LlamaIndex VectorStoreIndex backed by ChromaDB."""

from pathlib import Path

from llama_index.core import SimpleDirectoryReader, StorageContext, VectorStoreIndex
from llama_index.core.embeddings import BaseEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore
from loguru import logger

from backend.core.chroma import delete_collection, get_or_create_collection
from backend.core.exceptions import IndexingError
from backend.models.pipeline import PipelineConfig
from backend.repositories.vector_store_repo import get_vector_store_repo
from backend.services.chunking_service import chunk_documents
from backend.services.embedding_service import get_cached_embed_model


def _load_documents(file_path: Path):
    try:
        if file_path.suffix.lower() == ".pdf":
            return _load_pdf(file_path)
        reader = SimpleDirectoryReader(input_files=[str(file_path)])
        return reader.load_data()
    except IndexingError:
        raise
    except Exception as exc:
        raise IndexingError(f"Failed to load '{file_path.name}': {exc}") from exc


def _load_pdf(file_path: Path):
    """Use PyMuPDF for reliable text extraction from PDFs."""
    import fitz  # pymupdf

    from llama_index.core import Document

    doc = fitz.open(str(file_path))
    documents = []
    for page_num, page in enumerate(doc, start=1):
        text = page.get_text("text")
        if text.strip():
            documents.append(
                Document(
                    text=text,
                    metadata={"source": file_path.name, "page": page_num},
                )
            )
    doc.close()

    if not documents:
        raise IndexingError(f"No extractable text found in '{file_path.name}'. The PDF may be scanned/image-based.")

    logger.info(f"Extracted {len(documents)} page(s) from '{file_path.name}' via PyMuPDF")
    return documents


def build_index(
    document_id: str,
    file_path: Path,
    pipeline_config: PipelineConfig,
) -> str:
    """Index a document using the pipeline config. Returns the ChromaDB collection name."""
    vs_repo = get_vector_store_repo()

    if vs_repo.has_index(document_id, pipeline_config.id):
        collection_name = vs_repo.get_collection_name(document_id, pipeline_config.id)
        logger.info(f"Index already exists for doc={document_id} pipeline={pipeline_config.id}: {collection_name}")
        return collection_name  # type: ignore[return-value]

    embed_model = get_cached_embed_model(pipeline_config.embedding_model)
    documents = _load_documents(file_path)
    nodes = chunk_documents(documents, pipeline_config.chunking, embed_model=embed_model)

    collection_name = vs_repo.register(document_id, pipeline_config.id)
    chroma_collection = get_or_create_collection(collection_name)

    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    try:
        VectorStoreIndex(
            nodes=nodes,
            storage_context=storage_context,
            embed_model=embed_model,
            show_progress=False,
        )
    except Exception as exc:
        vs_repo.remove(document_id, pipeline_config.id)
        delete_collection(collection_name)
        raise IndexingError(f"Indexing failed: {exc}") from exc

    logger.info(f"Built index '{collection_name}' with {len(nodes)} nodes")
    return collection_name


def load_index(collection_name: str, embed_model: BaseEmbedding) -> VectorStoreIndex:
    chroma_collection = get_or_create_collection(collection_name)
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    return VectorStoreIndex.from_vector_store(
        vector_store=vector_store,
        storage_context=storage_context,
        embed_model=embed_model,
    )


def delete_index(document_id: str, pipeline_id: str) -> None:
    vs_repo = get_vector_store_repo()
    collection_name = vs_repo.get_collection_name(document_id, pipeline_id)
    if collection_name:
        delete_collection(collection_name)
        vs_repo.remove(document_id, pipeline_id)
        logger.info(f"Deleted index '{collection_name}'")
