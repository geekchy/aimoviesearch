"""Banana API endpoints."""

from __future__ import annotations

from fastapi import APIRouter

from app.schemas.banana import BananaEditRequest, BananaEditResponse
from app.services.runtime import get_banana_service

router = APIRouter(prefix="/api/banana", tags=["banana"])


@router.post("/edit", response_model=BananaEditResponse)
def submit_banana_edit(payload: BananaEditRequest) -> BananaEditResponse:
    return get_banana_service().submit_edit(payload)
