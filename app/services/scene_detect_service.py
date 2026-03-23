"""Scene/shot detection service."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

from app.core.config import get_settings
from app.core.logging import get_logger
from app.utils.ffmpeg_utils import probe_video
from app.utils.file_utils import write_json

logger = get_logger(__name__)

try:
    from scenedetect import SceneManager, open_video
    from scenedetect.detectors import AdaptiveDetector, ContentDetector

    SCENEDETECT_AVAILABLE = True
except Exception:  # pragma: no cover - optional dependency
    SCENEDETECT_AVAILABLE = False


@dataclass(slots=True)
class ShotBoundary:
    """Normalized shot boundary payload."""

    shot_index: int
    start_time: float
    end_time: float
    duration_seconds: float


class SceneDetectService:
    """Detect shot boundaries using PySceneDetect with a single-shot fallback."""

    def detect_scenes(
        self,
        video_path: Path,
        *,
        mode: str | None = None,
        threshold: float | None = None,
        export_json_path: Path | None = None,
    ) -> list[ShotBoundary]:
        settings = get_settings()
        active_mode = mode or settings.detection_mode
        active_threshold = (
            threshold if threshold is not None else settings.detection_threshold
        )

        boundaries = self._detect_with_library(
            video_path,
            mode=active_mode,
            threshold=active_threshold,
        )
        if not boundaries:
            boundaries = self._fallback_single_shot(video_path)

        if export_json_path is not None:
            write_json(export_json_path, [asdict(item) for item in boundaries])
        return boundaries

    def _detect_with_library(
        self,
        video_path: Path,
        *,
        mode: str,
        threshold: float,
    ) -> list[ShotBoundary]:
        if not SCENEDETECT_AVAILABLE:
            logger.warning("PySceneDetect not installed; falling back to single-shot mode")
            return []

        try:
            video = open_video(str(video_path))
            scene_manager = SceneManager()
            if mode == "detect-adaptive":
                detector = AdaptiveDetector(adaptive_threshold=threshold)
            else:
                detector = ContentDetector(threshold=threshold)
            scene_manager.add_detector(detector)
            scene_manager.detect_scenes(video)
            scene_list = scene_manager.get_scene_list(start_in_scene=True)
            boundaries: list[ShotBoundary] = []
            for index, (start_tc, end_tc) in enumerate(scene_list):
                start_time = float(start_tc.get_seconds())
                end_time = float(end_tc.get_seconds())
                if end_time <= start_time:
                    continue
                boundaries.append(
                    ShotBoundary(
                        shot_index=index,
                        start_time=start_time,
                        end_time=end_time,
                        duration_seconds=end_time - start_time,
                    )
                )
            return boundaries
        except Exception:
            logger.exception("Scene detection failed for %s", video_path)
            return []

    def _fallback_single_shot(self, video_path: Path) -> list[ShotBoundary]:
        metadata = probe_video(video_path)
        duration = float(metadata.get("duration_seconds") or 0.0)
        return [
            ShotBoundary(
                shot_index=0,
                start_time=0.0,
                end_time=duration,
                duration_seconds=duration,
            )
        ]
