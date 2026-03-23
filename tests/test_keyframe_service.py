"""Tests for keyframe timestamp selection."""

from app.services.keyframe_service import KeyframeService
from app.services.scene_detect_service import ShotBoundary


def test_keyframe_selection_includes_start_middle_end() -> None:
    service = KeyframeService()
    shot = ShotBoundary(shot_index=0, start_time=0.0, end_time=9.0, duration_seconds=9.0)

    timestamps = service.select_timestamps(shot, min_samples=3)

    assert timestamps[0] == 0.0
    assert len(timestamps) >= 3
    assert timestamps[-1] > timestamps[1]
