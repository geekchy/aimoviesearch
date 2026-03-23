"""Embedding-related job helpers."""

from __future__ import annotations

from app.db.session import session_scope
from app.services.runtime import get_video_ingest_service


def backfill_embeddings(video_id: int) -> int:
    """Backfill missing embeddings for a video."""

    with session_scope() as session:
        return get_video_ingest_service()._embed_pending_frames(  # noqa: SLF001
            session,
            video_id,
            job_id=f"embed_{video_id}",
        )
