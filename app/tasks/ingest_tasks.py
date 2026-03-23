"""Background ingest job helpers."""

from __future__ import annotations

from threading import Lock
from typing import Any
from uuid import uuid4

from app.core.constants import (
    JOB_STATUS_COMPLETED,
    JOB_STATUS_FAILED,
    JOB_STATUS_QUEUED,
    JOB_STATUS_RUNNING,
)
from app.core.logging import get_logger
from app.db.session import session_scope
from app.schemas.ingest import IngestVideoRequest
from app.services.runtime import get_video_ingest_service

logger = get_logger(__name__)


class JobRegistry:
    """In-memory job status registry for MVP background tasks."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._jobs: dict[str, dict[str, Any]] = {}

    def create_job(self, *, status: str = JOB_STATUS_QUEUED) -> str:
        job_id = f"ingest_{uuid4().hex[:12]}"
        with self._lock:
            self._jobs[job_id] = {"job_id": job_id, "status": status}
        return job_id

    def update_job(
        self,
        job_id: str,
        *,
        status: str,
        message: str | None = None,
        result: dict[str, Any] | None = None,
    ) -> None:
        with self._lock:
            payload = self._jobs.setdefault(job_id, {"job_id": job_id})
            payload["status"] = status
            if message is not None:
                payload["message"] = message
            if result is not None:
                payload["result"] = result

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            payload = self._jobs.get(job_id)
            return dict(payload) if payload else None


job_registry = JobRegistry()


def run_ingest_job(job_id: str, request_payload: dict[str, Any]) -> None:
    """Run the ingest pipeline in a background task."""

    job_registry.update_job(job_id, status=JOB_STATUS_RUNNING)
    try:
        request = IngestVideoRequest.model_validate(request_payload)
        with session_scope() as session:
            result = get_video_ingest_service().ingest_video(
                session,
                request,
                job_id=job_id,
            )
        job_registry.update_job(
            job_id,
            status=JOB_STATUS_COMPLETED,
            message="ingest completed",
            result=result,
        )
    except Exception as exc:
        logger.exception("Background ingest job failed: %s", job_id)
        job_registry.update_job(
            job_id,
            status=JOB_STATUS_FAILED,
            message=str(exc),
            result={"error": str(exc)},
        )
