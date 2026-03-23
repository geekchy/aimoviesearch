"""Browser-based control panel routes."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from app.core.config import get_settings

router = APIRouter(tags=["ui"])
templates = Jinja2Templates(directory=str(Path(__file__).resolve().parent / "templates"))


@router.get("/", response_class=HTMLResponse)
def dashboard(request: Request) -> HTMLResponse:
    """Render the lightweight browser UI."""

    settings = get_settings()
    demo_video_path = settings.raw_videos_dir / "demo_shots_v2.mp4"
    return templates.TemplateResponse(
        request,
        "index.html",
        {
            "request": request,
            "app_env": settings.app_env,
            "default_top_k": settings.default_top_k,
            "demo_video_path": str(demo_video_path).replace("\\", "/"),
            "sample_query": "中世纪石头大厅，火把照明，压迫感，审讯戏，中景，低机位，女人",
            "docs_url": "/docs",
        },
    )
