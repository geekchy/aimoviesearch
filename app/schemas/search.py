"""Schemas for search APIs."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ParsedQuerySchema(BaseModel):
    """Stable query parser output."""

    raw_query: str
    normalized_query: str
    genre: str | None = None
    scene_type: str | None = None
    lighting: str | None = None
    time_period: str | None = None
    mood: list[str] = Field(default_factory=list)
    camera: list[str] = Field(default_factory=list)
    props: list[str] = Field(default_factory=list)
    subjects: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)
    translated_keywords: list[str] = Field(default_factory=list)


class SearchFilters(BaseModel):
    """Optional metadata filters."""

    genre: str | None = None
    source_title: str | None = None
    time_period: str | None = None
    tags: list[str] = Field(default_factory=list)


class SearchRequest(BaseModel):
    """Text-to-reference search request."""

    query: str
    top_k: int = Field(default=10, ge=1, le=50)
    use_rerank: bool = True
    filters: SearchFilters = Field(default_factory=SearchFilters)
    candidate_pool: int | None = Field(default=None, ge=1, le=200)


class SearchResultItem(BaseModel):
    """Single ranked frame result."""

    frame_id: int
    video_id: int
    video_title: str
    shot_id: int
    timestamp_seconds: float
    image_path: str
    thumbnail_path: str | None = None
    vector_score: float
    rerank_score: float | None = None
    scene_summary: str | None = None
    camera_guess: str | None = None
    mood_guess: list[str] = Field(default_factory=list)
    props: list[str] = Field(default_factory=list)
    explanation: str | None = None


class SearchResponse(BaseModel):
    """Search response payload."""

    query: str
    parsed_query: ParsedQuerySchema
    results: list[SearchResultItem] = Field(default_factory=list)


class ShotFrameItem(BaseModel):
    """Frame summary nested under shot detail."""

    frame_id: int
    timestamp_seconds: float
    image_path: str
    thumbnail_path: str | None = None
    embedding_status: str
    vlm_status: str
    tags: dict[str, Any] = Field(default_factory=dict)


class ShotDetailResponse(BaseModel):
    """Shot detail response."""

    shot_id: int
    video_id: int
    video_title: str
    shot_index: int
    start_time: float
    end_time: float
    duration_seconds: float
    split_clip_path: str | None = None
    frames: list[ShotFrameItem] = Field(default_factory=list)
