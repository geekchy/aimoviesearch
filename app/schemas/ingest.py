"""Schemas for video ingest APIs."""

from __future__ import annotations

from pydantic import BaseModel, Field


class IngestVideoRequest(BaseModel):
    """Payload for importing a local video."""

    file_path: str
    title: str
    genre_tags: list[str] = Field(default_factory=list)
    source_note: str | None = None
    detection_mode: str | None = None
    detection_threshold: float | None = None
    split_clips: bool | None = None
    resume_if_exists: bool = True


class IngestVideoResponse(BaseModel):
    """Queued ingest response."""

    job_id: str
    status: str


class RawVideoFileItem(BaseModel):
    """Single file discovered in the raw videos directory."""

    file_name: str
    relative_path: str
    title_suggestion: str
    size_bytes: int
    modified_at: str


class RawVideoListResponse(BaseModel):
    """List of available local raw video files."""

    items: list[RawVideoFileItem] = Field(default_factory=list)


class RawVideoUploadResponse(BaseModel):
    """Response returned after uploading a video to the raw library."""

    file_name: str
    relative_path: str
    title_suggestion: str
    size_bytes: int
