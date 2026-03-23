"""SQLAlchemy ORM models."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import JSON, DateTime, Float, ForeignKey, Integer, String, Text, func
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """Base declarative model."""


class TimestampMixin:
    """Created timestamp shared by most tables."""

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )


class Video(TimestampMixin, Base):
    """Imported source video."""

    __tablename__ = "videos"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    source_path: Mapped[str] = mapped_column(String(1024), nullable=False, unique=True)
    normalized_path: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    duration_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    fps: Mapped[float | None] = mapped_column(Float, nullable=True)
    width: Mapped[int | None] = mapped_column(Integer, nullable=True)
    height: Mapped[int | None] = mapped_column(Integer, nullable=True)
    genre_tags: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    source_note: Mapped[str | None] = mapped_column(Text, nullable=True)

    shots: Mapped[list["Shot"]] = relationship(
        back_populates="video",
        cascade="all, delete-orphan",
    )
    frames: Mapped[list["Frame"]] = relationship(
        back_populates="video",
        cascade="all, delete-orphan",
    )


class Shot(TimestampMixin, Base):
    """Shot boundaries detected from a video."""

    __tablename__ = "shots"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    video_id: Mapped[int] = mapped_column(ForeignKey("videos.id"), nullable=False, index=True)
    shot_index: Mapped[int] = mapped_column(Integer, nullable=False)
    start_time: Mapped[float] = mapped_column(Float, nullable=False)
    end_time: Mapped[float] = mapped_column(Float, nullable=False)
    duration_seconds: Mapped[float] = mapped_column(Float, nullable=False)
    split_clip_path: Mapped[str | None] = mapped_column(String(1024), nullable=True)

    video: Mapped["Video"] = relationship(back_populates="shots")
    frames: Mapped[list["Frame"]] = relationship(
        back_populates="shot",
        cascade="all, delete-orphan",
    )


class Frame(TimestampMixin, Base):
    """Key frame extracted from a shot."""

    __tablename__ = "frames"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    video_id: Mapped[int] = mapped_column(ForeignKey("videos.id"), nullable=False, index=True)
    shot_id: Mapped[int] = mapped_column(ForeignKey("shots.id"), nullable=False, index=True)
    frame_index_in_shot: Mapped[int] = mapped_column(Integer, nullable=False)
    timestamp_seconds: Mapped[float] = mapped_column(Float, nullable=False)
    image_path: Mapped[str] = mapped_column(String(1024), nullable=False)
    thumbnail_path: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    width: Mapped[int | None] = mapped_column(Integer, nullable=True)
    height: Mapped[int | None] = mapped_column(Integer, nullable=True)
    embedding_status: Mapped[str] = mapped_column(String(32), nullable=False, default="pending")
    vlm_status: Mapped[str] = mapped_column(String(32), nullable=False, default="pending")

    video: Mapped["Video"] = relationship(back_populates="frames")
    shot: Mapped["Shot"] = relationship(back_populates="frames")
    embeddings: Mapped[list["FrameEmbedding"]] = relationship(
        back_populates="frame",
        cascade="all, delete-orphan",
    )
    tags: Mapped["FrameTag | None"] = relationship(
        back_populates="frame",
        cascade="all, delete-orphan",
        uselist=False,
    )


class FrameEmbedding(TimestampMixin, Base):
    """Metadata about stored frame embeddings."""

    __tablename__ = "frame_embeddings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    frame_id: Mapped[int] = mapped_column(ForeignKey("frames.id"), nullable=False, index=True)
    model_name: Mapped[str] = mapped_column(String(255), nullable=False)
    embedding_dim: Mapped[int] = mapped_column(Integer, nullable=False)
    vector_store_ref: Mapped[str] = mapped_column(String(255), nullable=False)

    frame: Mapped["Frame"] = relationship(back_populates="embeddings")


class FrameTag(TimestampMixin, Base):
    """Structured tags produced by a VLM or heuristic analysis."""

    __tablename__ = "frame_tags"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    frame_id: Mapped[int] = mapped_column(
        ForeignKey("frames.id"),
        nullable=False,
        index=True,
        unique=True,
    )
    scene_type: Mapped[str | None] = mapped_column(String(255), nullable=True)
    camera_type: Mapped[str | None] = mapped_column(String(255), nullable=True)
    lighting_type: Mapped[str | None] = mapped_column(String(255), nullable=True)
    mood_tags: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    props_tags: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    people_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    raw_vlm_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)

    frame: Mapped["Frame"] = relationship(back_populates="tags")


class SearchLog(TimestampMixin, Base):
    """Persisted search requests and results."""

    __tablename__ = "search_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    raw_query: Mapped[str] = mapped_column(Text, nullable=False)
    parsed_query_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    topk_requested: Mapped[int] = mapped_column(Integer, nullable=False)
    results_json: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list, nullable=False)
