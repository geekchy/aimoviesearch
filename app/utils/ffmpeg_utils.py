"""FFmpeg/FFprobe helper functions."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

from app.core.config import get_settings
from app.core.exceptions import AppError


def _run_command(command: list[str], timeout_seconds: float = 120.0) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_seconds,
        )
    except FileNotFoundError as exc:
        raise AppError(
            "FFMPEG_NOT_FOUND",
            f"binary not found: {command[0]}",
            status_code=500,
        ) from exc
    except subprocess.CalledProcessError as exc:
        raise AppError(
            "FFMPEG_COMMAND_FAILED",
            "ffmpeg command failed",
            status_code=500,
            details={"stderr": exc.stderr, "stdout": exc.stdout, "command": command},
        ) from exc


def check_ffmpeg_available() -> bool:
    """Return True if both ffmpeg and ffprobe are available."""

    settings = get_settings()
    return bool(shutil.which(settings.ffmpeg_binary) and shutil.which(settings.ffprobe_binary))


def probe_video(video_path: Path) -> dict[str, Any]:
    """Extract basic video metadata via ffprobe."""

    settings = get_settings()
    command = [
        settings.ffprobe_binary,
        "-v",
        "error",
        "-show_entries",
        "format=duration:stream=width,height,r_frame_rate,avg_frame_rate,codec_type",
        "-of",
        "json",
        str(video_path),
    ]
    result = _run_command(command, timeout_seconds=settings.request_timeout_seconds)
    payload = json.loads(result.stdout or "{}")
    streams = payload.get("streams", [])
    video_stream = next((stream for stream in streams if stream.get("codec_type") == "video"), {})
    fps_raw = video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate") or "0/1"
    numerator, denominator = fps_raw.split("/")
    fps = float(numerator) / float(denominator) if float(denominator) else 0.0
    return {
        "duration_seconds": float(payload.get("format", {}).get("duration", 0.0)),
        "width": int(video_stream.get("width", 0) or 0),
        "height": int(video_stream.get("height", 0) or 0),
        "fps": fps,
    }


def normalize_video(input_path: Path, output_path: Path) -> Path:
    """Normalize a video into an MP4 H.264/AAC container."""

    settings = get_settings()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        settings.ffmpeg_binary,
        "-y",
        "-i",
        str(input_path),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-c:a",
        "aac",
        str(output_path),
    ]
    _run_command(command, timeout_seconds=600.0)
    return output_path


def extract_frame(video_path: Path, timestamp_seconds: float, output_path: Path) -> Path:
    """Extract a single frame at a timestamp."""

    settings = get_settings()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        settings.ffmpeg_binary,
        "-y",
        "-ss",
        f"{timestamp_seconds:.3f}",
        "-i",
        str(video_path),
        "-frames:v",
        "1",
        "-q:v",
        "2",
        str(output_path),
    ]
    _run_command(command, timeout_seconds=120.0)
    return output_path


def split_clip(
    video_path: Path,
    start_time: float,
    end_time: float,
    output_path: Path,
) -> Path:
    """Export a shot clip to disk."""

    settings = get_settings()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    duration = max(end_time - start_time, 0.1)
    command = [
        settings.ffmpeg_binary,
        "-y",
        "-ss",
        f"{start_time:.3f}",
        "-i",
        str(video_path),
        "-t",
        f"{duration:.3f}",
        "-c",
        "copy",
        str(output_path),
    ]
    _run_command(command, timeout_seconds=240.0)
    return output_path
