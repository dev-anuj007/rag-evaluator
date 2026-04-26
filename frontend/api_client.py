"""Thin async HTTP client wrapping the FastAPI backend."""

import os
from typing import Any, Optional

import httpx

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")
API_PREFIX = "/api/v1"
BASE = f"{BACKEND_URL}{API_PREFIX}"
TIMEOUT = 300.0  # long timeout for indexing / evaluation runs


def _client() -> httpx.Client:
    return httpx.Client(base_url=BASE, timeout=TIMEOUT)


# ── Documents ─────────────────────────────────────────────────────────────────

def upload_document(file_bytes: bytes, filename: str, content_type: str) -> dict:
    with _client() as c:
        r = c.post("/documents/upload", files={"file": (filename, file_bytes, content_type)})
        r.raise_for_status()
        return r.json()


def list_documents() -> list[dict]:
    with _client() as c:
        r = c.get("/documents/")
        r.raise_for_status()
        return r.json()["documents"]


def delete_document(document_id: str) -> None:
    with _client() as c:
        r = c.delete(f"/documents/{document_id}")
        r.raise_for_status()


# ── Pipelines ─────────────────────────────────────────────────────────────────

def create_pipeline(payload: dict) -> dict:
    with _client() as c:
        r = c.post("/pipelines/", json=payload)
        r.raise_for_status()
        return r.json()


def list_pipelines() -> list[dict]:
    with _client() as c:
        r = c.get("/pipelines/")
        r.raise_for_status()
        return r.json()["pipelines"]


def get_pipeline(pipeline_id: str) -> dict:
    with _client() as c:
        r = c.get(f"/pipelines/{pipeline_id}")
        r.raise_for_status()
        return r.json()


def delete_pipeline(pipeline_id: str) -> None:
    with _client() as c:
        r = c.delete(f"/pipelines/{pipeline_id}")
        r.raise_for_status()


def get_embedding_models() -> list[dict]:
    with _client() as c:
        r = c.get("/pipelines/meta/embedding-models")
        r.raise_for_status()
        return r.json()["models"]


def get_rerankers() -> list[dict]:
    with _client() as c:
        r = c.get("/pipelines/meta/rerankers")
        r.raise_for_status()
        return r.json()["rerankers"]


def get_chunking_strategies() -> list[dict]:
    with _client() as c:
        r = c.get("/pipelines/meta/chunking-strategies")
        r.raise_for_status()
        return r.json()["strategies"]


# ── Runs ──────────────────────────────────────────────────────────────────────

def create_run(payload: dict) -> dict:
    with _client() as c:
        r = c.post("/runs/", json=payload)
        r.raise_for_status()
        return r.json()


def list_runs(document_id: Optional[str] = None, pipeline_id: Optional[str] = None) -> list[dict]:
    params: dict[str, str] = {}
    if document_id:
        params["document_id"] = document_id
    if pipeline_id:
        params["pipeline_id"] = pipeline_id
    with _client() as c:
        r = c.get("/runs/", params=params)
        r.raise_for_status()
        return r.json()["runs"]


def get_run(run_id: str) -> dict:
    with _client() as c:
        r = c.get(f"/runs/{run_id}")
        r.raise_for_status()
        return r.json()


# ── Evaluations ───────────────────────────────────────────────────────────────

def create_evaluation(run_id: str, metrics: list[str]) -> dict:
    with _client() as c:
        r = c.post("/evaluations/", json={"run_id": run_id, "metrics": metrics})
        r.raise_for_status()
        return r.json()


def list_evaluations(run_id: Optional[str] = None) -> list[dict]:
    params: dict[str, str] = {}
    if run_id:
        params["run_id"] = run_id
    with _client() as c:
        r = c.get("/evaluations/", params=params)
        r.raise_for_status()
        return r.json()["evaluations"]


def get_evaluation(eval_id: str) -> dict:
    with _client() as c:
        r = c.get(f"/evaluations/{eval_id}")
        r.raise_for_status()
        return r.json()


# ── Results ───────────────────────────────────────────────────────────────────

def compare_evaluations(evaluation_ids: list[str]) -> list[dict]:
    with _client() as c:
        r = c.post("/results/compare", json={"evaluation_ids": evaluation_ids})
        r.raise_for_status()
        return r.json()["comparison"]


def get_summary() -> dict:
    with _client() as c:
        r = c.get("/results/summary")
        r.raise_for_status()
        return r.json()
