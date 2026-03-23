"""Schemas for Banana API integration."""

from __future__ import annotations

from pydantic import BaseModel


class BananaEditRequest(BaseModel):
    """Banana edit submission payload."""

    reference_image_path: str
    edit_prompt: str
    mask_path: str | None = None
    character_reference_path: str | None = None


class BananaEditResponse(BaseModel):
    """Banana edit response."""

    job_id: str
    status: str
    result_url: str | None = None
    result_path: str | None = None
    provider_response: dict | None = None
