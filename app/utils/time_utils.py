"""Time helpers."""

from __future__ import annotations


def seconds_to_hhmmss(value: float) -> str:
    """Format seconds into HH:MM:SS.mmm."""

    hours = int(value // 3600)
    minutes = int((value % 3600) // 60)
    seconds = value % 60
    return f"{hours:02d}:{minutes:02d}:{seconds:06.3f}"


def midpoint(start: float, end: float) -> float:
    """Return the midpoint between two timestamps."""

    return (start + end) / 2
