"""FastAPI application entrypoint."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes_banana import router as banana_router
from app.api.routes_health import router as health_router
from app.api.routes_ingest import router as ingest_router
from app.api.routes_search import router as search_router
from app.core.config import get_settings
from app.core.exceptions import AppError
from app.core.logging import configure_logging, get_logger
from app.db.session import init_db
from app.schemas.common import APIError
from app.web.routes_ui import router as ui_router

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI):
    settings = get_settings()
    settings.ensure_directories()
    configure_logging()
    init_db()
    logger.info("Application started in %s mode", settings.app_env)
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="AI 真人剧参考检索与改写引擎",
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.exception_handler(AppError)
    async def handle_app_error(_: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=APIError(
                error_code=exc.error_code,
                message=exc.message,
                details=exc.details,
            ).model_dump(),
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(_: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled application error")
        return JSONResponse(
            status_code=500,
            content=APIError(
                error_code="INTERNAL_SERVER_ERROR",
                message=str(exc),
                details={},
            ).model_dump(),
        )

    app.mount(
        "/assets",
        StaticFiles(directory=str((Path(__file__).resolve().parent / "static"))),
        name="assets",
    )
    app.mount(
        "/data",
        StaticFiles(directory=str(settings.data_root.resolve())),
        name="data",
    )

    app.include_router(ui_router)
    app.include_router(health_router)
    app.include_router(ingest_router)
    app.include_router(search_router)
    app.include_router(banana_router)
    return app


app = create_app()
