"""Video ingest orchestration service."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.constants import SUPPORTED_VIDEO_EXTENSIONS
from app.core.exceptions import AppError
from app.core.logging import get_logger
from app.schemas.ingest import IngestVideoRequest
from app.services.embedding_service import EmbeddingService
from app.services.frame_tagging_service import FrameTaggingService
from app.services.keyframe_service import KeyframeService
from app.services.metadata_service import MetadataService
from app.services.scene_detect_service import SceneDetectService
from app.services.vector_store_service import VectorRecord, VectorStoreService
from app.utils.ffmpeg_utils import (
    check_ffmpeg_available,
    normalize_video,
    probe_video,
    split_clip,
)
from app.utils.file_utils import compute_file_sha1, stable_slug

logger = get_logger(__name__)


class VideoIngestService:
    """Run the full import pipeline for a local video."""

    def __init__(self) -> None:
        self.settings = get_settings()
        self.scene_detect_service = SceneDetectService()
        self.keyframe_service = KeyframeService()
        self.embedding_service = EmbeddingService()
        self.frame_tagging_service = FrameTaggingService(self.embedding_service)
        self.vector_store_service = VectorStoreService()
        self.metadata_service = MetadataService()

    def ingest_video(
        self,
        session: Session,
        request: IngestVideoRequest,
        *,
        job_id: str,
    ) -> dict[str, Any]:
        source_path = self._resolve_source_path(request.file_path)
        if not source_path.exists():
            raise AppError(
                "VIDEO_NOT_FOUND",
                f"video path does not exist: {source_path}",
                status_code=404,
            )
        if source_path.suffix.lower() not in SUPPORTED_VIDEO_EXTENSIONS:
            raise AppError(
                "UNSUPPORTED_VIDEO_FORMAT",
                f"unsupported video extension: {source_path.suffix}",
                status_code=400,
            )
        if not check_ffmpeg_available():
            raise AppError(
                "FFMPEG_NOT_AVAILABLE",
                "ffmpeg and ffprobe are required for ingest",
                status_code=500,
            )

        existing_video = self.metadata_service.get_video_by_source_path(
            session,
            str(source_path.resolve()),
        )
        if existing_video and not request.resume_if_exists:
            raise AppError(
                "VIDEO_ALREADY_IMPORTED",
                "video already exists in the catalog",
                status_code=409,
                details={"video_id": existing_video.id},
            )

        logger.info("[job_id=%s] Starting ingest for %s", job_id, source_path)
        video_metadata = probe_video(source_path)
        if existing_video is not None and existing_video.normalized_path:
            existing_normalized_path = Path(existing_video.normalized_path)
            normalized_path = (
                existing_normalized_path
                if existing_normalized_path.exists()
                else self._normalize_video(source_path)
            )
        else:
            normalized_path = self._normalize_video(source_path)

        if existing_video is None:
            video = self.metadata_service.create_video(
                session,
                title=request.title,
                source_path=str(source_path.resolve()),
                normalized_path=str(normalized_path.resolve()),
                duration_seconds=video_metadata.get("duration_seconds"),
                fps=video_metadata.get("fps"),
                width=video_metadata.get("width"),
                height=video_metadata.get("height"),
                genre_tags=request.genre_tags,
                source_note=request.source_note,
            )
            session.commit()
        else:
            video = existing_video
            if request.title and video.title != request.title:
                video.title = request.title
            video.normalized_path = str(normalized_path.resolve())
            if request.genre_tags:
                video.genre_tags = request.genre_tags
            if request.source_note:
                video.source_note = request.source_note
            session.commit()

        boundaries = self.scene_detect_service.detect_scenes(
            normalized_path,
            mode=request.detection_mode,
            threshold=request.detection_threshold,
            export_json_path=self.settings.indexes_dir
            / f"{stable_slug(request.title)}_scenes.json",
        )
        logger.info("[job_id=%s] Detected %s shots", job_id, len(boundaries))

        video_identifier = f"{video.id}_{stable_slug(video.title)}"
        extracted_frame_count = 0
        for boundary in boundaries:
            shot = self.metadata_service.get_shot_by_video_and_index(
                session,
                video_id=video.id,
                shot_index=boundary.shot_index,
            )

            if shot is not None and shot.frames and request.resume_if_exists:
                logger.info(
                    "[job_id=%s] Skipping existing shot %s with %s frames",
                    job_id,
                    shot.shot_index,
                    len(shot.frames),
                )
                continue

            split_clip_path = None
            should_split = (
                request.split_clips
                if request.split_clips is not None
                else self.settings.split_clips_enabled
            )
            if should_split:
                split_path = (
                    self.settings.split_clips_dir
                    / video_identifier
                    / f"shot_{boundary.shot_index:05d}.mp4"
                )
                if not split_path.exists():
                    split_clip(
                        normalized_path,
                        boundary.start_time,
                        boundary.end_time,
                        split_path,
                    )
                split_clip_path = str(split_path)

            if shot is None:
                shot = self.metadata_service.create_shot(
                    session,
                    video_id=video.id,
                    boundary=boundary,
                    split_clip_path=split_clip_path,
                )
            else:
                shot.split_clip_path = split_clip_path

            artifacts = self.keyframe_service.extract_keyframes(
                normalized_path,
                boundary,
                video_identifier=video_identifier,
            )
            for artifact in artifacts:
                self.metadata_service.create_frame(
                    session,
                    video_id=video.id,
                    shot_id=shot.id,
                    artifact=artifact,
                )
                extracted_frame_count += 1
            session.commit()
            logger.info(
                "[job_id=%s] Shot %s generated %s keyframes",
                job_id,
                boundary.shot_index,
                len(artifacts),
            )

        embedded_count = self._embed_pending_frames(session, video.id, job_id=job_id)

        summary = {
            "video_id": video.id,
            "title": video.title,
            "normalized_path": str(normalized_path),
            "shot_count": len(boundaries),
            "new_frame_count": extracted_frame_count,
            "embedded_frame_count": embedded_count,
        }
        logger.info("[job_id=%s] Finished ingest: %s", job_id, summary)
        return summary

    def _resolve_source_path(self, raw_path: str) -> Path:
        path = Path(raw_path).expanduser()
        if path.is_absolute():
            return path
        return (Path.cwd() / path).resolve()

    def _normalize_video(self, source_path: Path) -> Path:
        source_hash = compute_file_sha1(source_path)[:10]
        output_name = f"{stable_slug(source_path.stem)}_{source_hash}.mp4"
        output_path = self.settings.normalized_videos_dir / output_name
        if output_path.exists():
            return output_path
        return normalize_video(source_path, output_path)

    def _embed_pending_frames(
        self,
        session: Session,
        video_id: int,
        *,
        job_id: str,
    ) -> int:
        pending_frames = self.metadata_service.get_frames_pending_embedding(
            session,
            video_id=video_id,
        )
        if not pending_frames:
            return 0

        embedded_count = 0
        batch_size = max(self.settings.embedding_batch_size, 1)
        for start in range(0, len(pending_frames), batch_size):
            batch = pending_frames[start : start + batch_size]
            image_paths = [Path(frame.image_path) for frame in batch]
            vectors = self.embedding_service.embed_images(image_paths)

            records: list[VectorRecord] = []
            for frame, vector in zip(batch, vectors):
                self.metadata_service.upsert_frame_embedding(
                    session,
                    frame=frame,
                    model_name=self.embedding_service.model_name,
                    embedding_dim=int(vector.shape[0]),
                    vector_store_ref=self.settings.vector_index_name,
                )
                tag_payload = self.frame_tagging_service.analyze_frame(Path(frame.image_path))
                self.metadata_service.upsert_frame_tags(
                    session,
                    frame_id=frame.id,
                    scene_type=tag_payload["scene_type"],
                    camera_type=tag_payload["camera_type"],
                    lighting_type=tag_payload["lighting_type"],
                    mood_tags=tag_payload["mood_tags"],
                    props_tags=tag_payload["props_tags"],
                    people_count=tag_payload["people_count"],
                    raw_vlm_json=tag_payload["raw_vlm_json"],
                )
                session.refresh(frame)
                metadata = self.metadata_service.search_metadata_for_frame(frame)
                records.append(
                    VectorRecord(
                        frame_id=frame.id,
                        vector=vector,
                        metadata=metadata,
                    )
                )
                embedded_count += 1

            self.vector_store_service.upsert_embeddings(records)
            session.commit()
            logger.info(
                "[job_id=%s] Embedded batch of %s frames",
                job_id,
                len(batch),
            )

        return embedded_count
