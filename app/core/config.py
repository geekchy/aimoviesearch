"""Application configuration."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_env: str = "dev"
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    log_level: str = "INFO"

    data_root: Path = Path("./data")
    database_url: str = "sqlite:///./app.db"
    redis_url: str = "redis://localhost:6379/0"

    use_faiss: bool = True
    use_milvus: bool = False
    milvus_host: str = "localhost"
    milvus_port: int = 19530

    ffmpeg_binary: str = "ffmpeg"
    ffprobe_binary: str = "ffprobe"
    split_clips_enabled: bool = False

    openclip_model: str = "ViT-B-32"
    openclip_pretrained: str = "laion2b_s34b_b79k"
    embedding_batch_size: int = 8
    embedding_dim_fallback: int = 512

    vlm_provider: str = "local_qwen"
    qwen_base_url: str = "http://127.0.0.1:8001"
    qwen_model: str = "Qwen2.5-VL-7B-Instruct"
    qwen_timeout_seconds: float = 30.0

    banana_api_key: str = ""
    banana_base_url: str = ""
    banana_timeout_seconds: float = 30.0
    banana_max_retries: int = 2

    search_candidate_pool: int = 30
    keyframe_min_per_shot: int = 3
    keyframe_max_per_shot: int = 8
    keyframe_long_shot_threshold_seconds: float = 12.0
    detection_mode: str = "detect-content"
    detection_threshold: float = 27.0

    request_timeout_seconds: float = 30.0
    logs_dir_name: str = "logs"
    vector_index_name: str = "frame_index"

    query_parser_enable_llm: bool = False
    use_remote_vlm_rerank: bool = False

    default_top_k: int = 10
    max_top_k: int = 50

    extra_metadata: dict[str, str] = Field(default_factory=dict)

    @property
    def raw_videos_dir(self) -> Path:
        return self.data_root / "raw_videos"

    @property
    def normalized_videos_dir(self) -> Path:
        return self.data_root / "normalized_videos"

    @property
    def split_clips_dir(self) -> Path:
        return self.data_root / "split_clips"

    @property
    def keyframes_dir(self) -> Path:
        return self.data_root / "keyframes"

    @property
    def thumbnails_dir(self) -> Path:
        return self.data_root / "thumbnails"

    @property
    def indexes_dir(self) -> Path:
        return self.data_root / "indexes"

    @property
    def logs_dir(self) -> Path:
        return self.data_root / self.logs_dir_name

    @property
    def vector_index_path(self) -> Path:
        return self.indexes_dir / f"{self.vector_index_name}.faiss"

    @property
    def vector_metadata_path(self) -> Path:
        return self.indexes_dir / f"{self.vector_index_name}_metadata.json"

    @property
    def vector_numpy_path(self) -> Path:
        return self.indexes_dir / f"{self.vector_index_name}_vectors.npy"

    @property
    def embedding_cache_dir(self) -> Path:
        return self.indexes_dir / "embedding_cache"

    def ensure_directories(self) -> None:
        """Create all writable directories used by the application."""

        for path in (
            self.data_root,
            self.raw_videos_dir,
            self.normalized_videos_dir,
            self.split_clips_dir,
            self.keyframes_dir,
            self.thumbnails_dir,
            self.indexes_dir,
            self.logs_dir,
            self.embedding_cache_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    """Return a cached settings object."""

    settings = Settings()
    settings.ensure_directories()
    return settings
