class RAGEvaluatorError(Exception):
    """Base error for all application exceptions."""


class DocumentNotFoundError(RAGEvaluatorError):
    def __init__(self, document_id: str) -> None:
        super().__init__(f"Document '{document_id}' not found.")


class PipelineNotFoundError(RAGEvaluatorError):
    def __init__(self, pipeline_id: str) -> None:
        super().__init__(f"Pipeline config '{pipeline_id}' not found.")


class RunNotFoundError(RAGEvaluatorError):
    def __init__(self, run_id: str) -> None:
        super().__init__(f"Run '{run_id}' not found.")


class EvaluationNotFoundError(RAGEvaluatorError):
    def __init__(self, eval_id: str) -> None:
        super().__init__(f"Evaluation '{eval_id}' not found.")


class IndexingError(RAGEvaluatorError):
    pass


class EvaluationError(RAGEvaluatorError):
    pass


class UnsupportedEmbeddingModelError(RAGEvaluatorError):
    def __init__(self, model: str) -> None:
        super().__init__(f"Embedding model '{model}' is not supported.")


class UnsupportedChunkingStrategyError(RAGEvaluatorError):
    def __init__(self, strategy: str) -> None:
        super().__init__(f"Chunking strategy '{strategy}' is not supported.")
