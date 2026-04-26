from fastapi import APIRouter, Depends

from backend.api.dependencies import pipeline_service_dep
from backend.models.pipeline import PipelineConfig, PipelineConfigCreate, PipelineListResponse
from backend.services.embedding_service import AVAILABLE_EMBEDDING_MODELS
from backend.services.reranker_service import AVAILABLE_RERANKERS
from backend.services.pipeline_service import PipelineService

router = APIRouter()


@router.post("/", response_model=PipelineConfig, status_code=201)
def create_pipeline(
    data: PipelineConfigCreate,
    svc: PipelineService = Depends(pipeline_service_dep),
):
    return svc.create(data)


@router.get("/", response_model=PipelineListResponse)
def list_pipelines(svc: PipelineService = Depends(pipeline_service_dep)):
    pipelines = svc.list_pipelines()
    return PipelineListResponse(pipelines=pipelines, total=len(pipelines))


@router.get("/meta/embedding-models")
def list_embedding_models():
    return {"models": AVAILABLE_EMBEDDING_MODELS}


@router.get("/meta/rerankers")
def list_rerankers():
    return {"rerankers": AVAILABLE_RERANKERS}


@router.get("/meta/chunking-strategies")
def list_chunking_strategies():
    return {
        "strategies": [
            {"id": "sentence", "name": "Sentence Splitter", "description": "Split on sentence boundaries"},
            {"id": "fixed_size", "name": "Fixed Size", "description": "Fixed token/character chunks"},
            {"id": "token", "name": "Token Splitter", "description": "Split on token count"},
            {"id": "semantic", "name": "Semantic Splitter", "description": "Embedding-based semantic chunking"},
            {"id": "hierarchical", "name": "Hierarchical", "description": "Multi-granularity nested chunks"},
        ]
    }


@router.get("/{pipeline_id}", response_model=PipelineConfig)
def get_pipeline(pipeline_id: str, svc: PipelineService = Depends(pipeline_service_dep)):
    return svc.get(pipeline_id)


@router.delete("/{pipeline_id}", status_code=204)
def delete_pipeline(pipeline_id: str, svc: PipelineService = Depends(pipeline_service_dep)):
    svc.delete(pipeline_id)
