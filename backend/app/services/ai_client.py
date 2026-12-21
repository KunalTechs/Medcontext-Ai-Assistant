"""Async HTTP client communicating with the AI Engine microservice."""

from __future__ import annotations

from datetime import date
from typing import Any, Optional

import httpx

from app.core.config import get_settings


class AIServiceError(RuntimeError):
    """Raised when an AI Engine branch call fails."""


class AIEngineClient:
    """Async httpx wrapper around AI Engine endpoints with persistent connection pooling."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        timeout_seconds: float = 45.0,
        transport: Optional[httpx.AsyncBaseTransport] = None,
    ) -> None:
        settings = get_settings()
        self.base_url = (base_url or settings.AI_ENGINE_URL).rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.transport = transport
        self._client: Optional[httpx.AsyncClient] = None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                base_url=self.base_url,
                timeout=self.timeout_seconds,
                transport=self.transport,
                limits=httpx.Limits(max_keepalive_connections=20, max_connections=50),
            )
        return self._client

    async def aclose(self) -> None:
        """Close the underlying httpx connection pool."""
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
            self._client = None

    async def _request(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        client = self._get_client()
        try:
            return await client.request(method, url, **kwargs)
        except httpx.HTTPError as exc:
            raise AIServiceError(f"AI Engine request error ({method} {url}): {exc}") from exc

    async def extract_labs(
        self,
        file_bytes: bytes,
        filename: str,
        patient_age: Optional[int] = None,
        patient_sex: str = "unknown",
        fallback_date: Optional[date] = None,
    ) -> dict[str, Any]:
        """Call Stage 2 /api/ai/v1/labs/extract."""
        data: dict[str, str] = {"patient_sex": patient_sex}
        if patient_age is not None:
            data["patient_age"] = str(patient_age)
        if fallback_date is not None:
            data["fallback_date"] = fallback_date.isoformat()

        resp = await self._request(
            "POST",
            "/api/ai/v1/labs/extract",
            files={"file": (filename, file_bytes, "application/pdf")},
            data=data,
        )
        if resp.status_code != 200:
            raise AIServiceError(f"Lab extraction failed ({resp.status_code}): {resp.text}")
        return resp.json()

    async def analyze_xray(
        self,
        file_bytes: bytes,
        filename: str,
        body_part: str = "chest",
    ) -> dict[str, Any]:
        """Call Stage 3 /api/ai/v1/vision/analyze."""
        resp = await self._request(
            "POST",
            "/api/ai/v1/vision/analyze",
            files={"file": (filename, file_bytes, "application/octet-stream")},
            data={"body_part": body_part},
        )
        if resp.status_code != 200:
            raise AIServiceError(f"Vision analysis failed ({resp.status_code}): {resp.text}")
        return resp.json()

    async def analyze_nlp_rag(
        self,
        doctor_id: str,
        patient_id: str,
        case_id: str,
        clinical_notes: str,
        visit_date: Optional[str] = None,
        event_summary: Optional[str] = None,
    ) -> dict[str, Any]:
        """Call Stage 4 /api/ai/v1/nlp/analyze-rag."""
        payload = {
            "doctor_id": doctor_id,
            "patient_id": patient_id,
            "case_id": case_id,
            "clinical_notes": clinical_notes,
            "visit_date": visit_date,
            "event_summary": event_summary,
        }
        resp = await self._request("POST", "/api/ai/v1/nlp/analyze-rag", json=payload)
        if resp.status_code != 200:
            raise AIServiceError(f"NLP/RAG failed ({resp.status_code}): {resp.text}")
        return resp.json()

    async def fuse_and_synthesize(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Call Stages 5 & 7 /api/ai/v1/fusion/synthesize."""
        resp = await self._request("POST", "/api/ai/v1/fusion/synthesize", json=payload)
        if resp.status_code != 200:
            raise AIServiceError(f"Fusion/Synthesis failed ({resp.status_code}): {resp.text}")
        return resp.json()

    async def delete_patient_history(self, doctor_id: str, patient_id: str) -> None:
        """Delete patient-scoped Qdrant vectors via AI Engine."""
        resp = await self._request("DELETE", f"/api/ai/v1/nlp/patient/{doctor_id}/{patient_id}")
        if resp.status_code not in {200, 204, 404}:
            raise AIServiceError(
                f"Vector deletion failed ({resp.status_code}): {resp.text}"
            )


_shared_ai_client: Optional[AIEngineClient] = None


def get_shared_ai_client() -> AIEngineClient:
    """Return a process-wide pooled AIEngineClient instance."""
    global _shared_ai_client
    if _shared_ai_client is None:
        _shared_ai_client = AIEngineClient()
    return _shared_ai_client


async def close_shared_ai_client() -> None:
    """Close the process-wide AIEngineClient on application shutdown."""
    global _shared_ai_client
    if _shared_ai_client is not None:
        await _shared_ai_client.aclose()
        _shared_ai_client = None
