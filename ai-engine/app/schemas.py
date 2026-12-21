"""Pydantic v2 request/response contracts for the AI Engine microservice."""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from nlp_rag_pipeline.synthesizer import GroundedClinicalBrief


class VisionAnalyzeResponse(BaseModel):
    """Specialist X-Ray inference + base64 Grad-CAM PNG response."""

    body_part: str = "chest"
    findings: dict[str, float]
    thresholds: dict[str, float] = Field(default_factory=dict)
    flagged_findings: list[str] = Field(default_factory=list)
    top_finding: str
    top_probability: float
    embedding_256: list[float]
    m_v: int = 1
    gradcam_png_base64: str
    is_dicom: bool = False
    quality_warnings: list[str] = Field(default_factory=list)
    model_mode: Literal["onnx", "fallback"]


class NLPRagRequest(BaseModel):
    """Request to encode clinical notes and upsert/retrieve patient-scoped Qdrant context."""

    doctor_id: str = Field(..., min_length=1)
    patient_id: str = Field(..., min_length=1)
    case_id: str = Field(..., min_length=1)
    clinical_notes: str = ""
    visit_date: Optional[str] = None
    event_summary: Optional[str] = None
    top_k_history: int = Field(5, ge=1, le=20)
    top_k_guidelines: int = Field(2, ge=0, le=10)


class RetrievedChunkDTO(BaseModel):
    """Serialized RAG passage with source citation."""

    chunk_id: str
    text: str
    score: float
    source_label: str
    visit_date: Optional[str] = None
    chunk_type: str = "clinical_note"


class NLPRagResponse(BaseModel):
    """Frozen BioBERT 768-d embedding, clinical entities, and scoped RAG chunks."""

    embedding_768: list[float]
    m_t: int
    present_entities: list[str] = Field(default_factory=list)
    negated_entities: list[str] = Field(default_factory=list)
    patient_history_chunks: list[RetrievedChunkDTO] = Field(default_factory=list)
    guideline_chunks: list[RetrievedChunkDTO] = Field(default_factory=list)
    model_mode: Literal["onnx", "fallback"]


class FusionSynthesizeRequest(BaseModel):
    """Inputs for Stage 5 (Gated Fusion) + Stage 7 (Grounded Brief Synthesis)."""

    body_part: str = "chest"
    z_v: Optional[list[float]] = None
    z_t: Optional[list[float]] = None
    m_v: int = Field(0, ge=0, le=1)
    m_t: int = Field(0, ge=0, le=1)
    labs: list[dict[str, Any]] = Field(default_factory=list)
    vision_findings: dict[str, float] = Field(default_factory=dict)
    vision_top_prob: Optional[float] = None
    diff_summary: Optional[dict[str, Any]] = None
    present_entities: list[str] = Field(default_factory=list)
    negated_entities: list[str] = Field(default_factory=list)
    patient_history_chunks: list[dict[str, Any]] = Field(default_factory=list)
    guideline_chunks: list[dict[str, Any]] = Field(default_factory=list)
    enable_differential_module: Optional[bool] = None


class DifferentialCandidateDTO(BaseModel):
    """Research-only differential hypothesis item."""

    condition: str
    confidence_band: str
    supporting: list[str] = Field(default_factory=list)
    contradicting: list[str] = Field(default_factory=list)


class FusionSynthesizeResponse(BaseModel):
    """Calibrated multimodal risk profile + source-cited clinical brief."""

    calibrated_score: float
    risk_tier: Literal["LOW", "MODERATE", "HIGH", "CRITICAL"]
    vision_gate: float
    text_gate: float
    modality_mask: list[int]
    fusion_model_mode: Literal["onnx", "fallback"]
    fused_findings: dict[str, float] = Field(default_factory=dict)
    brief: GroundedClinicalBrief
    differential_hypotheses: list[DifferentialCandidateDTO] = Field(default_factory=list)


class GuidelineSeedRequest(BaseModel):
    """Payload to index a clinical reference passage into Qdrant."""

    guideline_id: str = Field(..., min_length=1)
    source_label: str = Field(..., min_length=1)
    text: str = Field(..., min_length=10)


class AIHealthResponse(BaseModel):
    """Readiness report showing loaded ONNX vs fallback modes."""

    status: str
    vision_mode: Literal["onnx", "fallback"]
    vision_models: dict[str, str] = Field(default_factory=dict)
    biobert_mode: Literal["onnx", "fallback"]
    fusion_mode: Literal["onnx", "fallback"]
    qdrant_mode: str
