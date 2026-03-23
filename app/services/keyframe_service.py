"""Key frame extraction service."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from app.core.config import get_settings
from app.core.logging import get_logger
from app.services.scene_detect_service import ShotBoundary
from app.utils.ffmpeg_utils import extract_frame
from app.utils.file_utils import stable_slug
from app.utils.image_utils import create_thumbnail, get_image_size

logger = get_logger(__name__)


@dataclass(slots=True)
class KeyframeArtifact:
    """Single extracted keyframe."""

    frame_index_in_shot: int
    timestamp_seconds: float
    image_path: Path
    thumbnail_path: Path
    width: int | None
    height: int | None


class KeyframeService:
    """Extract representative keyframes for each detected shot."""

    def select_timestamps(
        self,
        shot: ShotBoundary,
        *,
        min_samples: int | None = None,
        max_samples: int | None = None,
        long_shot_threshold_seconds: float | None = None,
    ) -> list[float]:
        settings = get_settings()
        min_count = min_samples or settings.keyframe_min_per_shot
        max_count = max_samples or settings.keyframe_max_per_shot
        threshold = (
            long_shot_threshold_seconds
            if long_shot_threshold_seconds is not None
            else settings.keyframe_long_shot_threshold_seconds
        )

        duration = max(shot.duration_seconds, 0.0)
        safe_end = max(
            shot.start_time,
            shot.end_time - min(0.04, duration / 10 if duration else 0.0),
        )
        target_count = (
            min_count
            if duration <= threshold
            else min(max_count, max(min_count + 2, 5))
        )

        if target_count <= 1 or safe_end <= shot.start_time:
            return [round(shot.start_time, 3)]

        timestamps = [
            round(
                shot.start_time
                + ((safe_end - shot.start_time) * index / (target_count - 1)),
                3,
            )
            for index in range(target_count)
        ]

        deduped: list[float] = []
        seen: set[float] = set()
        for timestamp in timestamps:
            if timestamp not in seen:
                seen.add(timestamp)
                deduped.append(timestamp)
        return deduped

    def extract_keyframes(
        self,
        video_path: Path,
        shot: ShotBoundary,
        *,
        video_identifier: str,
    ) -> list[KeyframeArtifact]:
        settings = get_settings()
        shot_dir = (
            settings.keyframes_dir
            / stable_slug(video_identifier)
            / f"shot_{shot.shot_index:05d}"
        )
        thumb_dir = (
            settings.thumbnails_dir
            / stable_slug(video_identifier)
            / f"shot_{shot.shot_index:05d}"
        )

        artifacts: list[KeyframeArtifact] = []
        for frame_index, timestamp in enumerate(self.select_timestamps(shot)):
            image_path = shot_dir / f"frame_{frame_index:02d}_{int(timestamp * 1000):08d}.jpg"
            thumbnail_path = (
                thumb_dir / f"frame_{frame_index:02d}_{int(timestamp * 1000):08d}.jpg"
            )

            extract_frame(video_path, timestamp, image_path)
            create_thumbnail(image_path, thumbnail_path)
            width, height = get_image_size(image_path)
            artifacts.append(
                KeyframeArtifact(
                    frame_index_in_shot=frame_index,
                    timestamp_seconds=timestamp,
                    image_path=image_path,
                    thumbnail_path=thumbnail_path,
                    width=width,
                    height=height,
                )
            )

        logger.info(
            "Extracted %s keyframes for shot %s from %s",
            len(artifacts),
            shot.shot_index,
            video_path,
        )
        return artifacts
