"""FastAPI Core Gateway entrypoint with CORS, DB lifespan, and health check."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.v1.router import api_v1_router
from app.core.config import get_settings
from app.db.session import get_db, init_db
from app.services.ai_client import close_shared_ai_client

settings = get_settings()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Ensure local SQLite/dev tables exist on startup and clean up HTTP pools on shutdown."""
    await init_db()
    try:
        yield
    finally:
        await close_shared_ai_client()


app = FastAPI(
    title=settings.APP_NAME,
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(GZipMiddleware, minimum_size=1000)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_v1_router, prefix=settings.API_V1_PREFIX)


@app.get("/health", tags=["System"])
async def health_check(db: AsyncSession = Depends(get_db)) -> JSONResponse:
    """Verify API readiness and database connectivity."""
    try:
        await db.execute(text("SELECT 1"))
    except Exception as exc:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "status": "degraded",
                "environment": settings.ENVIRONMENT,
                "database": "disconnected",
                "detail": str(exc),
            },
        )
    return JSONResponse(
        status_code=status.HTTP_200_OK,
        content={
            "status": "ok",
            "environment": settings.ENVIRONMENT,
            "database": "connected",
            "storage_backend": settings.STORAGE_BACKEND,
            "enable_differential_module": settings.ENABLE_DIFFERENTIAL_MODULE,
        },
    )
