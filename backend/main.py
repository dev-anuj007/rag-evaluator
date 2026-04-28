from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from loguru import logger
from dotenv import load_dotenv
load_dotenv()
logger.info("All env variables are loaded")
from backend.config import settings
from backend.core.exceptions import (
    DocumentNotFoundError,
    EvaluationNotFoundError,
    EvaluationError,
    IndexingError,
    PipelineNotFoundError,
    RunNotFoundError,
)
from backend.api.routes import documents, pipelines, runs, evaluations, results


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator:
    settings.ensure_dirs()
    logger.info("RAG Evaluator API starting up")
    yield
    logger.info("RAG Evaluator API shutting down")


app = FastAPI(
    title=settings.app_name,
    version="0.1.0",
    description="Evaluate and compare RAG pipeline configurations",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Exception handlers ────────────────────────────────────────────────────────

@app.exception_handler(DocumentNotFoundError)
@app.exception_handler(PipelineNotFoundError)
@app.exception_handler(RunNotFoundError)
@app.exception_handler(EvaluationNotFoundError)
async def not_found_handler(request: Request, exc: Exception) -> JSONResponse:
    return JSONResponse(status_code=404, content={"detail": str(exc)})


@app.exception_handler(IndexingError)
@app.exception_handler(EvaluationError)
async def processing_error_handler(request: Request, exc: Exception) -> JSONResponse:
    return JSONResponse(status_code=422, content={"detail": str(exc)})


# ── Routers ───────────────────────────────────────────────────────────────────

app.include_router(documents.router, prefix=f"{settings.api_prefix}/documents", tags=["documents"])
app.include_router(pipelines.router, prefix=f"{settings.api_prefix}/pipelines", tags=["pipelines"])
app.include_router(runs.router, prefix=f"{settings.api_prefix}/runs", tags=["runs"])
app.include_router(evaluations.router, prefix=f"{settings.api_prefix}/evaluations", tags=["evaluations"])
app.include_router(results.router, prefix=f"{settings.api_prefix}/results", tags=["results"])


@app.get("/health", tags=["health"])
async def health() -> dict:
    return {"status": "ok", "version": "0.1.0"}
