"""Zero-cost local volume storage adapter with optional MinIO / S3 / R2 hook."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Protocol

from app.core.config import get_settings


class StorageAdapter(Protocol):
    """Unified object storage interface for raw X-rays, lab PDFs, and Grad-CAM overlays."""

    def save_bytes(self, key: str, data: bytes) -> str:
        ...

    def read_bytes(self, key: str) -> bytes:
        ...

    def delete(self, key: str) -> None:
        ...

    def exists(self, key: str) -> bool:
        ...


class LocalStorageAdapter:
    """Default $0 filesystem/Docker-volume storage with path-traversal protection."""

    def __init__(self, base_dir: str | Path) -> None:
        self.base_dir = Path(base_dir).resolve()
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _resolve_safe_path(self, key: str) -> Path:
        cleaned_key = key.lstrip("/\\")
        target = (self.base_dir / cleaned_key).resolve()
        if self.base_dir not in target.parents and target != self.base_dir:
            raise ValueError(f"Unsafe storage key outside base directory: {key}")
        return target

    def save_bytes(self, key: str, data: bytes) -> str:
        target = self._resolve_safe_path(key)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        return key.lstrip("/\\").replace("\\", "/")

    def read_bytes(self, key: str) -> bytes:
        target = self._resolve_safe_path(key)
        if not target.exists():
            raise FileNotFoundError(f"Stored object not found: {key}")
        return target.read_bytes()

    def delete(self, key: str) -> None:
        target = self._resolve_safe_path(key)
        if target.exists():
            target.unlink()

    def exists(self, key: str) -> bool:
        target = self._resolve_safe_path(key)
        return target.is_file()


class S3StorageAdapter:
    """Optional S3-compatible adapter (MinIO or Cloudflare R2) enabled via STORAGE_BACKEND=s3."""

    def __init__(
        self,
        endpoint_url: str | None,
        access_key: str | None,
        secret_key: str | None,
        bucket_name: str,
    ) -> None:
        import boto3  # Lazy import so local $0 deployments need zero AWS SDK overhead

        self.bucket_name = bucket_name
        self._client = boto3.client(
            "s3",
            endpoint_url=endpoint_url,
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
        )

    def save_bytes(self, key: str, data: bytes) -> str:
        clean_key = key.lstrip("/\\").replace("\\", "/")
        self._client.put_object(Bucket=self.bucket_name, Key=clean_key, Body=data)
        return clean_key

    def read_bytes(self, key: str) -> bytes:
        clean_key = key.lstrip("/\\").replace("\\", "/")
        resp = self._client.get_object(Bucket=self.bucket_name, Key=clean_key)
        return resp["Body"].read()

    def delete(self, key: str) -> None:
        clean_key = key.lstrip("/\\").replace("\\", "/")
        self._client.delete_object(Bucket=self.bucket_name, Key=clean_key)

    def exists(self, key: str) -> bool:
        from botocore.exceptions import ClientError

        clean_key = key.lstrip("/\\").replace("\\", "/")
        try:
            self._client.head_object(Bucket=self.bucket_name, Key=clean_key)
            return True
        except ClientError:
            return False


@lru_cache(maxsize=1)
def get_storage_adapter() -> StorageAdapter:
    """Instantiate configured storage backend ($0 local volume by default)."""
    settings = get_settings()
    if settings.STORAGE_BACKEND == "s3":
        return S3StorageAdapter(
            endpoint_url=settings.S3_ENDPOINT_URL,
            access_key=settings.S3_ACCESS_KEY,
            secret_key=settings.S3_SECRET_KEY,
            bucket_name=settings.S3_BUCKET_NAME,
        )
    return LocalStorageAdapter(settings.LOCAL_STORAGE_DIR)
