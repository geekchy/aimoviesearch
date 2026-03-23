"""Shared API schemas."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class APIError(BaseModel):
    """Structured error response."""

    error_code: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class JobStatusResponse(BaseModel):
    """Background job state."""

    job_id: str
    status: str
    message: str | None = None
    result: dict[str, Any] | None = None


class HealthResponse(BaseModel):
    """Simple health probe payload."""

    status: str = "ok"
    environment: str
    vector_backend: str
    database_url: str
