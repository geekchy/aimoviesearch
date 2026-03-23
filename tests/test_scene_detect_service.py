"""Tests for scene detection fallback behavior."""

from pathlib import Path

from app.services.scene_detect_service import SceneDetectService


def test_scene_detect_falls_back_to_single_shot(monkeypatch) -> None:
    service = SceneDetectService()
    monkeypatch.setattr(
        service,
        "_detect_with_library",
        lambda *args, **kwargs: [],
    )
    monkeypatch.setattr(
        "app.services.scene_detect_service.probe_video",
        lambda _: {"duration_seconds": 12.5},
    )

    shots = service.detect_scenes(Path("dummy.mp4"))
    assert len(shots) == 1
    assert shots[0].start_time == 0.0
    assert shots[0].end_time == 12.5
