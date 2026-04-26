# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Install dependencies (Python 3.11+ required)
uv sync

# Run backend (auto-reloads on backend/ changes)
uv run uvicorn backend.main:app --reload --reload-dir backend --port 8000 --log-level debug

# Run frontend
uv run streamlit run frontend/app.py

# Tests
uv run pytest                        # all tests
uv run pytest tests/test_api/        # API integration tests
uv run pytest tests/test_services/   # service unit tests
uv run pytest -v                     # verbose

# Lint / format / type-check
uv run ruff check backend frontend tests
uv run ruff format backend frontend tests
uv run mypy backend
```

Streamlit UI: http://localhost:8501 | FastAPI docs: http://localhost:8000/docs

## Architecture

Two-process app: a **FastAPI backend** (`backend/`) and a **Streamlit frontend** (`frontend/`). The frontend communicates with the backend exclusively via HTTP using `httpx` (`frontend/api_client.py`).

### Backend layers

```
API routes (backend/api/routes/)
  └─ FastAPI Depends() via backend/api/dependencies.py
      └─ Services (backend/services/)
          └─ Repositories (backend/repositories/) + ChromaDB + JSON files
```

All data persists to `data/` (gitignored): uploads, pipeline configs, run results, evaluations, and ChromaDB vector store.

### Request lifecycle for a RAG query

1. **Upload** — `DocumentService` saves file + metadata JSON to `data/uploads/`
2. **Pipeline config** — `PipelineService` persists a `PipelineConfig` JSON to `data/pipelines/`
3. **Run** (background task, polled by frontend):
   - `IndexingService` loads the document (PyMuPDF for PDFs, SimpleDirectoryReader otherwise), chunks it via `ChunkingService`, embeds with `EmbeddingService`, and stores into a ChromaDB collection named `{doc_id}_{pipeline_id}`
   - `GenerationService` retrieves top-k chunks (similarity or MMR), optionally reranks, then synthesizes a response via OpenAI LLM
   - `RunResult` JSON written to `data/results/runs/`
4. **Evaluate** (background task) — `EvaluationService` runs RAGAS metrics against the run result; `EvaluationResult` JSON written to `data/results/evaluations/`

### Key design patterns

**Singleton services** — each service module exposes a `get_<name>_service()` function that lazily creates and caches a module-level global; injected into routes via `Depends()`.

**Embedding model format** — `<provider>/<model-id>` (e.g., `openai/text-embedding-3-small`). Models are lazy-loaded and cached with `@lru_cache(maxsize=4)` in `embedding_service.py`.

**Chunking strategies** — LlamaIndex `NodeParser` wrappers. Five strategies: `sentence`, `fixed_size`, `token`, `semantic` (requires embed model), `hierarchical`.

**Background task polling** — long-running runs and evaluations are dispatched via FastAPI `BackgroundTasks`; the frontend polls `GET /runs/{id}` or `GET /evaluations/{id}` until `status` reaches `"completed"` or `"failed"`. Status transitions: `pending → running → completed|failed`.

**Exception mapping** — domain exceptions in `backend/core/exceptions.py` (`DocumentNotFoundError`, `PipelineNotFoundError`, etc.) are mapped to HTTP 404/422 in `main.py` exception handlers.

**Persistence** — no ORM; all entities use Pydantic `model_dump_json()` / `model_validate_json()` directly to/from JSON files. Lists are sorted by `mtime` descending.

**Logging** — uses `loguru`, not stdlib `logging`.

## Configuration

Copy `.env.example` to `.env`. Required keys depend on selected models:

| Key | When needed |
|-----|-------------|
| `OPENAI_API_KEY` | OpenAI embeddings, LLM synthesis, LLM reranker |
| `COHERE_API_KEY` | Cohere embeddings or Cohere reranker |
| `OPENAI_MODEL` | LLM for generation (default: `gpt-4o-mini`) |
| `BACKEND_URL` | Frontend → backend URL (default: `http://localhost:8000`) |

All paths and settings are centralised in `backend/config.py` (Pydantic `BaseSettings`).

## Tests

`tests/conftest.py` has an **autouse** `patch_settings` fixture that redirects all `data/` paths to a temp directory — tests never touch the real `data/` folder. `pytest-asyncio` is configured with `asyncio_mode = "auto"`.

## Extending the system

To add an **embedding model**: add to `AVAILABLE_EMBEDDING_MODELS` and `get_embed_model()` in `backend/services/embedding_service.py`, then add the value to the `EmbeddingModel` `Literal` in `backend/models/pipeline.py`.

To add a **reranker**: same pattern in `backend/services/reranker_service.py` + `RerankerStrategy` literal.

To add a **chunking strategy**: add a branch in `get_node_parser()` in `backend/services/chunking_service.py` + `ChunkingStrategy` literal + a test in `tests/test_services/test_chunking_service.py`.

## Code style

Use comments only for complex or non-obvious code. Do not comment straightforward logic.

Follow object-oriented design: encapsulate logic in classes, keep methods focused, and avoid leaking implementation details across layers.

Follow service-oriented architecture: business logic lives in services (`backend/services/`), routes only handle HTTP concerns, and repositories own all data-access. Do not bypass layers — routes must not call repositories directly, and services must not contain HTTP-specific code.
