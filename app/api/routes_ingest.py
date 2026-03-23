"""Video ingest endpoints."""

from __future__ import annotations

import shutil
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, File, UploadFile

from app.core.config import get_settings
from app.core.constants import JOB_STATUS_QUEUED
from app.core.constants import SUPPORTED_VIDEO_EXTENSIONS
from app.core.exceptions import AppError
from app.schemas.common import JobStatusResponse
from app.schemas.ingest import (
    IngestVideoRequest,
    IngestVideoResponse,
    RawVideoFileItem,
    RawVideoListResponse,
    RawVideoUploadResponse,
)
from app.tasks.ingest_tasks import job_registry, run_ingest_job

router = APIRouter(prefix="/api/ingest", tags=["ingest"])


@router.post("/video", response_model=IngestVideoResponse)
def ingest_video(
    payload: IngestVideoRequest,
    background_tasks: BackgroundTasks,
) -> IngestVideoResponse:
    job_id = job_registry.create_job(status=JOB_STATUS_QUEUED)
    background_tasks.add_task(run_ingest_job, job_id, payload.model_dump())
    return IngestVideoResponse(job_id=job_id, status=JOB_STATUS_QUEUED)


@router.get("/raw-videos", response_model=RawVideoListResponse)
def list_raw_videos() -> RawVideoListResponse:
    settings = get_settings()
    items: list[RawVideoFileItem] = []
    for path in sorted(settings.raw_videos_dir.iterdir(), key=lambda item: item.name.lower()):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_VIDEO_EXTENSIONS:
            continue
        stat = path.stat()
        items.append(
            RawVideoFileItem(
                file_name=path.name,
                relative_path=_relative_to_cwd(path),
                title_suggestion=path.stem,
                size_bytes=int(stat.st_size),
                modified_at=datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
            )
        )
    return RawVideoListResponse(items=items)


@router.post("/upload", response_model=RawVideoUploadResponse)
def upload_raw_video(file: UploadFile = File(...)) -> RawVideoUploadResponse:
    settings = get_settings()
    if not file.filename:
        raise AppError(
            "UPLOAD_FILENAME_MISSING",
            "uploaded file must include a filename",
            status_code=400,
        )

    source_name = Path(file.filename).name
    suffix = Path(source_name).suffix.lower()
    if suffix not in SUPPORTED_VIDEO_EXTENSIONS:
        raise AppError(
            "UNSUPPORTED_VIDEO_FORMAT",
            f"unsupported video extension: {suffix}",
            status_code=400,
        )

    destination = _dedupe_destination(settings.raw_videos_dir / source_name)
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        with destination.open("wb") as handle:
            shutil.copyfileobj(file.file, handle)
    finally:
        file.file.close()

    stat = destination.stat()
    return RawVideoUploadResponse(
        file_name=destination.name,
        relative_path=_relative_to_cwd(destination),
        title_suggestion=destination.stem,
        size_bytes=int(stat.st_size),
    )


@router.get("/jobs/{job_id}", response_model=JobStatusResponse)
def get_ingest_job(job_id: str) -> JobStatusResponse:
    job = job_registry.get_job(job_id)
    if job is None:
        raise AppError(
            "JOB_NOT_FOUND",
            f"job not found: {job_id}",
            status_code=404,
        )
    return JobStatusResponse.model_validate(job)


def _relative_to_cwd(path: Path) -> str:
    try:
        relative = path.resolve().relative_to(Path.cwd().resolve())
        return relative.as_posix()
    except ValueError:
        return str(path.resolve())


def _dedupe_destination(destination: Path) -> Path:
    if not destination.exists():
        return destination

    stem = destination.stem
    suffix = destination.suffix
    counter = 1
    while True:
        candidate = destination.with_name(f"{stem}_{counter}{suffix}")
        if not candidate.exists():
            return candidate
        counter += 1
