"""Banana API client wrapper."""

from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
from uuid import uuid4

import httpx

from app.core.config import get_settings
from app.core.exceptions import AppError
from app.core.logging import get_logger
from app.schemas.banana import BananaEditRequest, BananaEditResponse

logger = get_logger(__name__)


class BananaService:
    """Submit edit jobs to Banana or return a local mock response."""

    def __init__(self) -> None:
        self.settings = get_settings()

    def submit_edit(self, payload: BananaEditRequest) -> BananaEditResponse:
        reference_path = Path(payload.reference_image_path)
        if not reference_path.exists():
            raise AppError(
                "REFERENCE_IMAGE_NOT_FOUND",
                f"reference image does not exist: {reference_path}",
                status_code=404,
            )

        if not self.settings.banana_base_url or not self.settings.banana_api_key:
            return BananaEditResponse(
                job_id=f"banana_mock_{uuid4().hex[:12]}",
                status="mock_pending",
                result_path=None,
                provider_response={
                    "message": "Banana API is not configured; returning mock response.",
                },
            )

        url = self.settings.banana_base_url.rstrip("/") + "/edit"
        headers = {"Authorization": f"Bearer {self.settings.banana_api_key}"}

        for attempt in range(1, self.settings.banana_max_retries + 2):
            try:
                logger.info("Submitting Banana edit request to %s (attempt %s)", url, attempt)
                with httpx.Client(timeout=self.settings.banana_timeout_seconds) as client:
                    with ExitStack() as stack:
                        reference_handle = stack.enter_context(reference_path.open("rb"))
                        files = {
                            "reference_image": (
                                reference_path.name,
                                reference_handle,
                                "image/jpeg",
                            )
                        }
                        data = {
                            "edit_prompt": payload.edit_prompt,
                        }
                        if payload.mask_path:
                            mask_path = Path(payload.mask_path)
                            if mask_path.exists():
                                mask_handle = stack.enter_context(mask_path.open("rb"))
                                files["mask"] = (
                                    mask_path.name,
                                    mask_handle,
                                    "image/png",
                                )
                        if payload.character_reference_path:
                            data["character_reference_path"] = payload.character_reference_path

                        response = client.post(url, headers=headers, data=data, files=files)
                        response.raise_for_status()
                        body = response.json()
                        logger.info(
                            "Banana edit request succeeded with status %s",
                            body.get("status") or "submitted",
                        )

                return BananaEditResponse(
                    job_id=str(body.get("job_id") or body.get("id") or uuid4().hex),
                    status=str(body.get("status") or "submitted"),
                    result_url=body.get("result_url"),
                    result_path=body.get("result_path"),
                    provider_response=body,
                )
            except Exception as exc:
                logger.exception("Banana request failed on attempt %s", attempt)
                if attempt > self.settings.banana_max_retries:
                    raise AppError(
                        "BANANA_REQUEST_FAILED",
                        "failed to submit Banana edit request",
                        status_code=502,
                        details={"attempts": attempt, "error": str(exc)},
                    ) from exc

        raise AppError(
            "BANANA_REQUEST_FAILED",
            "failed to submit Banana edit request",
            status_code=502,
        )
