"""Metadata persistence and serialization helpers."""

from __future__ import annotations

from typing import Any, Iterable

from sqlalchemy import Select, select
from sqlalchemy.orm import Session, joinedload, selectinload

from app.core.constants import EMBEDDING_STATUS_COMPLETED, VLM_STATUS_COMPLETED
from app.db.models import Frame, FrameEmbedding, FrameTag, SearchLog, Shot, Video
from app.schemas.search import SearchResultItem, ShotDetailResponse, ShotFrameItem
from app.services.keyframe_service import KeyframeArtifact
from app.services.scene_detect_service import ShotBoundary


class MetadataService:
    """Database read/write helpers shared by routes, scripts, and jobs."""

    def get_video_by_source_path(self, session: Session, source_path: str) -> Video | None:
        statement = select(Video).where(Video.source_path == source_path)
        return session.scalar(statement)

    def create_video(
        self,
        session: Session,
        *,
        title: str,
        source_path: str,
        normalized_path: str,
        duration_seconds: float | None,
        fps: float | None,
        width: int | None,
        height: int | None,
        genre_tags: list[str],
        source_note: str | None,
    ) -> Video:
        video = Video(
            title=title,
            source_path=source_path,
            normalized_path=normalized_path,
            duration_seconds=duration_seconds,
            fps=fps,
            width=width,
            height=height,
            genre_tags=genre_tags,
            source_note=source_note,
        )
        session.add(video)
        session.flush()
        return video

    def create_shot(
        self,
        session: Session,
        *,
        video_id: int,
        boundary: ShotBoundary,
        split_clip_path: str | None,
    ) -> Shot:
        shot = Shot(
            video_id=video_id,
            shot_index=boundary.shot_index,
            start_time=boundary.start_time,
            end_time=boundary.end_time,
            duration_seconds=boundary.duration_seconds,
            split_clip_path=split_clip_path,
        )
        session.add(shot)
        session.flush()
        return shot

    def get_shot_by_video_and_index(
        self,
        session: Session,
        *,
        video_id: int,
        shot_index: int,
    ) -> Shot | None:
        statement = (
            select(Shot)
            .options(selectinload(Shot.frames))
            .where(Shot.video_id == video_id, Shot.shot_index == shot_index)
        )
        return session.scalar(statement)

    def create_frame(
        self,
        session: Session,
        *,
        video_id: int,
        shot_id: int,
        artifact: KeyframeArtifact,
    ) -> Frame:
        frame = Frame(
            video_id=video_id,
            shot_id=shot_id,
            frame_index_in_shot=artifact.frame_index_in_shot,
            timestamp_seconds=artifact.timestamp_seconds,
            image_path=str(artifact.image_path),
            thumbnail_path=str(artifact.thumbnail_path),
            width=artifact.width,
            height=artifact.height,
        )
        session.add(frame)
        session.flush()
        return frame

    def upsert_frame_embedding(
        self,
        session: Session,
        *,
        frame: Frame,
        model_name: str,
        embedding_dim: int,
        vector_store_ref: str,
    ) -> FrameEmbedding:
        embedding = session.scalar(
            select(FrameEmbedding).where(FrameEmbedding.frame_id == frame.id)
        )
        if embedding is None:
            embedding = FrameEmbedding(
                frame_id=frame.id,
                model_name=model_name,
                embedding_dim=embedding_dim,
                vector_store_ref=vector_store_ref,
            )
            session.add(embedding)
        else:
            embedding.model_name = model_name
            embedding.embedding_dim = embedding_dim
            embedding.vector_store_ref = vector_store_ref

        frame.embedding_status = EMBEDDING_STATUS_COMPLETED
        session.flush()
        return embedding

    def upsert_frame_tags(
        self,
        session: Session,
        *,
        frame_id: int,
        scene_type: str | None,
        camera_type: str | None,
        lighting_type: str | None,
        mood_tags: list[str],
        props_tags: list[str],
        people_count: int | None,
        raw_vlm_json: dict[str, Any],
    ) -> FrameTag:
        tags = session.scalar(select(FrameTag).where(FrameTag.frame_id == frame_id))
        if tags is None:
            tags = FrameTag(frame_id=frame_id)
            session.add(tags)

        tags.scene_type = scene_type
        tags.camera_type = camera_type
        tags.lighting_type = lighting_type
        tags.mood_tags = mood_tags
        tags.props_tags = props_tags
        tags.people_count = people_count
        tags.raw_vlm_json = raw_vlm_json
        frame = session.get(Frame, frame_id)
        if frame is not None:
            frame.vlm_status = VLM_STATUS_COMPLETED
        session.flush()
        return tags

    def get_frames_pending_embedding(
        self,
        session: Session,
        *,
        video_id: int | None = None,
    ) -> list[Frame]:
        statement: Select[tuple[Frame]] = (
            select(Frame)
            .options(joinedload(Frame.video), joinedload(Frame.tags), joinedload(Frame.shot))
            .where(Frame.embedding_status != EMBEDDING_STATUS_COMPLETED)
            .order_by(Frame.id.asc())
        )
        if video_id is not None:
            statement = statement.where(Frame.video_id == video_id)
        return list(session.scalars(statement))

    def list_all_frames(self, session: Session) -> list[Frame]:
        statement = (
            select(Frame)
            .options(joinedload(Frame.video), joinedload(Frame.tags), joinedload(Frame.shot))
            .order_by(Frame.id.asc())
        )
        return list(session.scalars(statement))

    def get_frames_by_ids(self, session: Session, frame_ids: Iterable[int]) -> list[Frame]:
        ids = list(frame_ids)
        if not ids:
            return []
        statement = (
            select(Frame)
            .options(joinedload(Frame.video), joinedload(Frame.tags), joinedload(Frame.shot))
            .where(Frame.id.in_(ids))
        )
        rows = list(session.scalars(statement))
        order = {frame_id: index for index, frame_id in enumerate(ids)}
        return sorted(rows, key=lambda frame: order.get(frame.id, 0))

    def get_shot_detail(self, session: Session, shot_id: int) -> ShotDetailResponse | None:
        statement = (
            select(Shot)
            .options(
                joinedload(Shot.video),
                selectinload(Shot.frames).joinedload(Frame.tags),
            )
            .where(Shot.id == shot_id)
        )
        shot = session.scalar(statement)
        if shot is None:
            return None
        return ShotDetailResponse(
            shot_id=shot.id,
            video_id=shot.video_id,
            video_title=shot.video.title,
            shot_index=shot.shot_index,
            start_time=shot.start_time,
            end_time=shot.end_time,
            duration_seconds=shot.duration_seconds,
            split_clip_path=shot.split_clip_path,
            frames=[
                ShotFrameItem(
                    frame_id=frame.id,
                    timestamp_seconds=frame.timestamp_seconds,
                    image_path=frame.image_path,
                    thumbnail_path=frame.thumbnail_path,
                    embedding_status=frame.embedding_status,
                    vlm_status=frame.vlm_status,
                    tags=frame.tags.raw_vlm_json if frame.tags else {},
                )
                for frame in sorted(shot.frames, key=lambda item: item.frame_index_in_shot)
            ],
        )

    def serialize_search_result(
        self,
        frame: Frame,
        *,
        vector_score: float,
        rerank_score: float | None = None,
        scene_summary: str | None = None,
        camera_guess: str | None = None,
        mood_guess: list[str] | None = None,
        props: list[str] | None = None,
        explanation: str | None = None,
    ) -> SearchResultItem:
        return SearchResultItem(
            frame_id=frame.id,
            video_id=frame.video_id,
            video_title=frame.video.title,
            shot_id=frame.shot_id,
            timestamp_seconds=frame.timestamp_seconds,
            image_path=frame.image_path,
            thumbnail_path=frame.thumbnail_path,
            vector_score=vector_score,
            rerank_score=rerank_score,
            scene_summary=scene_summary or (frame.tags.scene_type if frame.tags else None),
            camera_guess=camera_guess or (frame.tags.camera_type if frame.tags else None),
            mood_guess=mood_guess or (frame.tags.mood_tags if frame.tags else []),
            props=props or (frame.tags.props_tags if frame.tags else []),
            explanation=explanation,
        )

    def search_metadata_for_frame(self, frame: Frame) -> dict[str, Any]:
        tags = frame.tags
        merged_tags = []
        if frame.video.genre_tags:
            merged_tags.extend(frame.video.genre_tags)
        if tags:
            merged_tags.extend(tags.mood_tags)
            merged_tags.extend(tags.props_tags)
            if tags.scene_type:
                merged_tags.append(tags.scene_type)
            if tags.camera_type:
                merged_tags.append(tags.camera_type)
            if tags.lighting_type:
                merged_tags.append(tags.lighting_type)

        return {
            "video_id": frame.video_id,
            "video_title": frame.video.title,
            "shot_id": frame.shot_id,
            "genre_tags": frame.video.genre_tags,
            "time_period": (
                "medieval"
                if any("medieval" in tag for tag in frame.video.genre_tags)
                else None
            ),
            "tags": list(dict.fromkeys(merged_tags)),
            "scene_type": tags.scene_type if tags else None,
            "camera_type": tags.camera_type if tags else None,
            "lighting_type": tags.lighting_type if tags else None,
            "mood_tags": tags.mood_tags if tags else [],
            "props_tags": tags.props_tags if tags else [],
        }

    def log_search(
        self,
        session: Session,
        *,
        raw_query: str,
        parsed_query_json: dict[str, Any],
        topk_requested: int,
        results_json: list[dict[str, Any]],
    ) -> SearchLog:
        record = SearchLog(
            raw_query=raw_query,
            parsed_query_json=parsed_query_json,
            topk_requested=topk_requested,
            results_json=results_json,
        )
        session.add(record)
        session.flush()
        return record
