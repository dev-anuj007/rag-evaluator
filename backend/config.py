from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # App
    app_name: str = "RAG Evaluator"
    api_prefix: str = "/api/v1"
    debug: bool = False

    # Paths
    data_dir: Path = BASE_DIR / "data"
    uploads_dir: Path = BASE_DIR / "data" / "uploads"
    chroma_dir: Path = BASE_DIR / "data" / "chroma"
    results_dir: Path = BASE_DIR / "data" / "results"
    pipelines_dir: Path = BASE_DIR / "data" / "pipelines"

    # LLM
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"

    # Cohere
    cohere_api_key: str = ""

    # Default chunking
    default_chunk_size: int = 512
    default_chunk_overlap: int = 50

    # Frontend
    backend_url: str = "http://localhost:8000"

    def ensure_dirs(self) -> None:
        for d in (self.uploads_dir, self.chroma_dir, self.results_dir, self.pipelines_dir):
            d.mkdir(parents=True, exist_ok=True)


settings = Settings()
