"""Patient-scoped Qdrant vector store enforcing mandatory doctor_id + patient_id filters."""

from __future__ import annotations

import os
import uuid
from dataclasses import dataclass
from typing import Optional

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    VectorParams,
)

PATIENT_COLLECTION = "patient_history"
GUIDELINES_COLLECTION = "clinical_guidelines"
VECTOR_DIM = 768


@dataclass
class RetrievedChunk:
    """Ranked RAG context passage with source citation tag."""

    chunk_id: str
    text: str
    score: float
    source_label: str
    visit_date: Optional[str] = None
    chunk_type: str = "clinical_note"


def chunk_clinical_text(text: str, max_words: int = 120, overlap: int = 25) -> list[str]:
    """Split clinical notes or guideline passages into overlapping word chunks."""
    words = (text or "").split()
    if not words:
        return []
    if len(words) <= max_words:
        return [" ".join(words)]

    chunks: list[str] = []
    step = max(1, max_words - overlap)
    for start in range(0, len(words), step):
        piece = words[start : start + max_words]
        if piece:
            chunks.append(" ".join(piece))
        if start + max_words >= len(words):
            break
    return chunks


class PatientQdrantStore:
    """Multi-tenant Qdrant client supporting Qdrant Cloud/Docker or in-memory tests."""

    def __init__(
        self,
        url: Optional[str] = None,
        api_key: Optional[str] = None,
        in_memory: bool = False,
    ) -> None:
        resolved_url = url if url is not None else os.getenv("QDRANT_URL", "").strip()
        resolved_key = api_key if api_key is not None else os.getenv("QDRANT_API_KEY", "").strip()

        if in_memory or not resolved_url:
            self.client = QdrantClient(":memory:")
            self.mode = "memory"
        else:
            self.client = QdrantClient(
                url=resolved_url,
                api_key=resolved_key or None,
                timeout=10.0,
            )
            self.mode = "remote"

        self._ensure_collections()

    def _ensure_collections(self) -> None:
        existing = {c.name for c in self.client.get_collections().collections}
        for name in (PATIENT_COLLECTION, GUIDELINES_COLLECTION):
            if name not in existing:
                self.client.create_collection(
                    collection_name=name,
                    vectors_config=VectorParams(size=VECTOR_DIM, distance=Distance.COSINE),
                )
        if self.mode == "remote":
            for field_name in ("doctor_id", "patient_id"):
                self.client.create_payload_index(
                    collection_name=PATIENT_COLLECTION,
                    field_name=field_name,
                    field_schema=PayloadSchemaType.KEYWORD,
                )

    @staticmethod
    def _validate_tenant(doctor_id: str, patient_id: str) -> None:
        if not doctor_id or not doctor_id.strip():
            raise ValueError("doctor_id is mandatory for patient vector operations.")
        if not patient_id or not patient_id.strip():
            raise ValueError("patient_id is mandatory for patient vector operations.")

    def upsert_patient_chunk(
        self,
        doctor_id: str,
        patient_id: str,
        case_id: str,
        text: str,
        vector: list[float],
        source_label: str,
        visit_date: Optional[str] = None,
        chunk_type: str = "clinical_note",
        chunk_index: int = 0,
    ) -> str:
        """Store a patient-scoped embedding chunk tagged with mandatory tenant IDs."""
        self._validate_tenant(doctor_id, patient_id)
        point_id = str(
            uuid.uuid5(
                uuid.NAMESPACE_URL,
                f"{doctor_id}:{patient_id}:{case_id}:{chunk_type}:{chunk_index}",
            )
        )
        payload = {
            "doctor_id": doctor_id,
            "patient_id": patient_id,
            "case_id": case_id,
            "text": text,
            "source_label": source_label,
            "visit_date": visit_date,
            "chunk_type": chunk_type,
        }
        self.client.upsert(
            collection_name=PATIENT_COLLECTION,
            points=[PointStruct(id=point_id, vector=vector, payload=payload)],
        )
        return point_id

    def search_patient_history(
        self,
        doctor_id: str,
        patient_id: str,
        query_vector: list[float],
        limit: int = 5,
    ) -> list[RetrievedChunk]:
        """Retrieve patient history strictly filtered by doctor_id AND patient_id."""
        self._validate_tenant(doctor_id, patient_id)
        tenant_filter = Filter(
            must=[
                FieldCondition(key="doctor_id", match=MatchValue(value=doctor_id)),
                FieldCondition(key="patient_id", match=MatchValue(value=patient_id)),
            ]
        )
        response = self.client.query_points(
            collection_name=PATIENT_COLLECTION,
            query=query_vector,
            query_filter=tenant_filter,
            limit=limit,
            with_payload=True,
        )
        return [
            RetrievedChunk(
                chunk_id=str(pt.id),
                text=str((pt.payload or {}).get("text", "")),
                score=round(float(pt.score), 4),
                source_label=str((pt.payload or {}).get("source_label", "[Note]")),
                visit_date=(pt.payload or {}).get("visit_date"),
                chunk_type=str((pt.payload or {}).get("chunk_type", "clinical_note")),
            )
            for pt in response.points
        ]

    def delete_patient_history(self, doctor_id: str, patient_id: str) -> None:
        """Delete all stored vector chunks scoped to (doctor_id, patient_id)."""
        self._validate_tenant(doctor_id, patient_id)
        tenant_filter = Filter(
            must=[
                FieldCondition(key="doctor_id", match=MatchValue(value=doctor_id)),
                FieldCondition(key="patient_id", match=MatchValue(value=patient_id)),
            ]
        )
        self.client.delete(
            collection_name=PATIENT_COLLECTION,
            points_selector=FilterSelector(filter=tenant_filter),
        )

    def upsert_guideline_chunk(
        self,
        guideline_id: str,
        chunk_index: int,
        text: str,
        vector: list[float],
        source_label: str,
    ) -> str:
        """Index public WHO/ICMR reference passage into shared clinical_guidelines."""
        point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"guideline:{guideline_id}:{chunk_index}"))
        self.client.upsert(
            collection_name=GUIDELINES_COLLECTION,
            points=[
                PointStruct(
                    id=point_id,
                    vector=vector,
                    payload={"text": text, "source_label": source_label, "chunk_type": "guideline"},
                )
            ],
        )
        return point_id

    def search_guidelines(self, query_vector: list[float], limit: int = 3) -> list[RetrievedChunk]:
        """Retrieve top relevant WHO/ICMR reference passages."""
        response = self.client.query_points(
            collection_name=GUIDELINES_COLLECTION,
            query=query_vector,
            limit=limit,
            with_payload=True,
        )
        return [
            RetrievedChunk(
                chunk_id=str(pt.id),
                text=str((pt.payload or {}).get("text", "")),
                score=round(float(pt.score), 4),
                source_label=str((pt.payload or {}).get("source_label", "[Guideline]")),
                chunk_type="guideline",
            )
            for pt in response.points
        ]
