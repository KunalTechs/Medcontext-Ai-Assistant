"""Application configuration and feature flags loaded from environment."""

from functools import lru_cache
import logging
from typing import Literal, Optional

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)
_DEFAULT_INSECURE_JWT = "dev-insecure-change-in-production-32bytes"


class Settings(BaseSettings):
    """Runtime settings for the MedContext AI FastAPI Gateway."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    APP_NAME: str = "MedContext AI Backend"
    ENVIRONMENT: Literal["development", "staging", "production"] = "development"
    API_V1_PREFIX: str = "/api/v1"

    # Database (Neon/Docker PostgreSQL in prod, SQLite async fallback locally)
    DATABASE_URL: str = "sqlite+aiosqlite:///./medcontext_dev.db"

    # JWT Security
    JWT_SECRET_KEY: str = _DEFAULT_INSECURE_JWT
    JWT_ALGORITHM: str = "HS256"
    JWT_EXPIRE_MINUTES: int = 1440

    # CORS
    CORS_ORIGINS: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]

    # Object Storage ($0 local volume default; optional MinIO / S3 / R2)
    STORAGE_BACKEND: Literal["local", "s3"] = "local"
    LOCAL_STORAGE_DIR: str = "./local_storage"
    S3_ENDPOINT_URL: Optional[str] = None
    S3_ACCESS_KEY: Optional[str] = None
    S3_SECRET_KEY: Optional[str] = None
    S3_BUCKET_NAME: str = "medcontext-files"

    # Internal AI Engine Microservice
    AI_ENGINE_URL: str = "http://localhost:8001"

    # Feature Flags
    ENABLE_DIFFERENTIAL_MODULE: bool = False

    @model_validator(mode="after")
    def _warn_insecure_jwt_in_prod(self) -> "Settings":
        if self.ENVIRONMENT != "development" and self.JWT_SECRET_KEY == _DEFAULT_INSECURE_JWT:
            logger.warning(
                "JWT_SECRET_KEY is set to the default development secret in %s environment!",
                self.ENVIRONMENT,
            )
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
