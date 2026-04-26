import os
import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

os.environ.setdefault("OPENAI_API_KEY", "test-key")
os.environ.setdefault("COHERE_API_KEY", "test-key")


@pytest.fixture(scope="session")
def tmp_data_dir():
    with tempfile.TemporaryDirectory() as d:
        yield Path(d)


@pytest.fixture(scope="session", autouse=True)
def patch_settings(tmp_data_dir):
    """Redirect all data dirs to a temp directory for tests."""
    from backend import config as cfg

    cfg.settings.uploads_dir = tmp_data_dir / "uploads"
    cfg.settings.chroma_dir = tmp_data_dir / "chroma"
    cfg.settings.results_dir = tmp_data_dir / "results"
    cfg.settings.pipelines_dir = tmp_data_dir / "pipelines"
    cfg.settings.data_dir = tmp_data_dir
    cfg.settings.ensure_dirs()


@pytest.fixture
def client(patch_settings):
    from backend.main import app

    with TestClient(app) as c:
        yield c


@pytest.fixture
def sample_txt_file(tmp_data_dir) -> Path:
    p = tmp_data_dir / "sample.txt"
    p.write_text("The quick brown fox jumps over the lazy dog. " * 50)
    return p
