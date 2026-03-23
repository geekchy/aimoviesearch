"""Shared pytest fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image


def _clear_runtime_caches() -> None:
    from app.core.config import get_settings
    from app.db.session import get_engine, get_session_factory
    from app.services.runtime import (
        get_banana_service,
        get_embedding_service,
        get_metadata_service,
        get_query_parser_service,
        get_rerank_service,
        get_vector_store_service,
        get_video_ingest_service,
    )

    get_settings.cache_clear()
    get_engine.cache_clear()
    get_session_factory.cache_clear()
    get_banana_service.cache_clear()
    get_embedding_service.cache_clear()
    get_metadata_service.cache_clear()
    get_query_parser_service.cache_clear()
    get_rerank_service.cache_clear()
    get_vector_store_service.cache_clear()
    get_video_ingest_service.cache_clear()


@pytest.fixture
def app_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    data_root = tmp_path / "data"
    database_path = tmp_path / "test.db"
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{database_path.as_posix()}")
    monkeypatch.setenv("USE_FAISS", "false")
    monkeypatch.setenv("USE_REMOTE_VLM_RERANK", "false")
    _clear_runtime_caches()
    yield tmp_path
    _clear_runtime_caches()


@pytest.fixture
def client(app_env: Path) -> TestClient:
    from app.main import create_app

    app = create_app()
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def sample_image(tmp_path: Path) -> Path:
    image_path = tmp_path / "frame.jpg"
    Image.new("RGB", (640, 360), color=(120, 80, 40)).save(image_path)
    return image_path
