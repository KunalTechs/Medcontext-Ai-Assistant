"""Pydantic schemas for case runs, modality snapshots, and longitudinal diffs."""

from __future__ import annotations

from datetime import date, datetime
from enum import Enum
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class DiffColor(str, Enum):
    """UI highlight color for longitudinal clinical change cards."""

    RED = "red"        # Worsened or new abnormal finding
    AMBER = "amber"    # Persistent abnormal finding
    GREEN = "green"    # Improved or resolved finding
    NEUTRAL = "neutral"  # Stable normal finding


class DiffStatus(str, Enum):
    """Semantic classification of visit-to-visit change."""

    WORSENED = "WORSENED"
    NEW_ABNORMAL = "NEW_ABNORMAL"
    PERSISTENT_ABNORMAL = "PERSISTENT_ABNORMAL"
    IMPROVED = "IMPROVED"
    RESOLVED = "RESOLVED"
    STABLE_NORMAL = "STABLE_NORMAL"


class LabObservationSnapshot(BaseModel):
    """Normalized biomarker snapshot used for longitudinal comparison."""

    test_name: str
    display_name: str
    value: float
    unit: str = ""
    ref_low: Optional[float] = None
    ref_high: Optional[float] = None
    flag: str = "UNKNOWN"  # NORMAL | LOW | HIGH | CRITICAL_LOW | CRITICAL_HIGH | UNKNOWN
    observed_date: Optional[date] = None
    source_page: Optional[int] = None


class ImagingFindingSnapshot(BaseModel):
    """Chest X-ray region/pathology probability snapshot."""

    finding_name: str
    display_name: Optional[str] = None
    probability: float = Field(..., ge=0.0, le=1.0)
    threshold: float = Field(0.5, ge=0.0, le=1.0)
    region: Optional[str] = None
    observed_date: Optional[date] = None


class DiffItem(BaseModel):
    """Single Red/Amber/Green diff entry for a lab biomarker or imaging finding."""

    modality: Literal["lab", "imaging"]
    key: str
    display_name: str
    color: DiffColor
    status: DiffStatus
    unit: str = ""
    prior_value: Optional[float] = None
    current_value: float
    abs_delta: Optional[float] = None
    pct_delta: Optional[float] = None
    prior_flag: Optional[str] = None
    current_flag: str
    summary: str
    citation: str


class LongitudinalDiffResult(BaseModel):
    """Structured visit-to-visit comparison output consumed by UI & brief synthesis."""

    patient_id: str
    prior_case_id: Optional[str] = None
    prior_visit_date: Optional[datetime] = None
    current_visit_date: Optional[datetime] = None
    has_prior_visit: bool = False
    red_items: list[DiffItem] = Field(default_factory=list)
    amber_items: list[DiffItem] = Field(default_factory=list)
    green_items: list[DiffItem] = Field(default_factory=list)
    stable_normal_items: list[DiffItem] = Field(default_factory=list)
    counts: dict[str, int] = Field(default_factory=dict)


class CaseStatusResponse(BaseModel):
    """Lightweight polling status payload for async case execution."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    patient_id: str
    doctor_id: str
    status: str
    visit_date: datetime
    has_vision: bool
    has_labs: bool
    has_notes: bool
    risk_score: Optional[float] = None
    error_message: Optional[str] = None
    updated_at: datetime


class AuditLogResponse(BaseModel):
    """Clinician review action persisted to immutable audit_logs."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    case_run_id: str
    doctor_id: str
    action: str
    clinician_notes: Optional[str] = None
    edited_payload: Optional[dict[str, Any]] = None
    created_at: datetime


class ClinicianSignOffRequest(BaseModel):
    """Approve / Edit / Flag payload from ClinicianSignOffBar."""

    action: Literal["APPROVED", "EDITED", "FLAGGED"]
    clinician_notes: Optional[str] = Field(None, max_length=2000)
    edited_payload: Optional[dict[str, Any]] = None


class CaseDetailResponse(BaseModel):
    """Full 4-panel CaseWorkspace payload."""

    id: str
    patient_id: str
    doctor_id: str
    status: str
    visit_date: datetime
    has_vision: bool
    has_labs: bool
    has_notes: bool
    xray_url: Optional[str] = None
    prior_xray_url: Optional[str] = None
    gradcam_url: Optional[str] = None
    lab_pdf_url: Optional[str] = None
    clinical_notes: Optional[str] = None
    labs: list[LabObservationSnapshot] = Field(default_factory=list)
    vision_findings: Optional[dict[str, Any]] = None
    diff_summary: Optional[dict[str, Any]] = None
    evidence_brief: Optional[dict[str, Any]] = None
    risk_score: Optional[float] = None
    error_message: Optional[str] = None
    audit_logs: list[AuditLogResponse] = Field(default_factory=list)
    created_at: datetime
    updated_at: datetime


class LabTrendPoint(BaseModel):
    """Single biomarker point across visits for Recharts LabTrendChart."""

    case_id: str
    visit_date: datetime
    observed_date: Optional[date] = None
    test_name: str
    display_name: str
    value: float
    unit: str
    ref_low: Optional[float] = None
    ref_high: Optional[float] = None
    flag: str


class LabTrendSeriesResponse(BaseModel):
    """Multi-visit biomarker history grouped by canonical test_name."""

    patient_id: str
    series: dict[str, list[LabTrendPoint]] = Field(default_factory=dict)


class SimulatorIngestRequest(BaseModel):
    """Hospital HMS / RIS-PACS / LIS webhook simulator payload."""

    mrn: str = Field(..., min_length=2, max_length=64)
    patient_name: str = Field(..., min_length=2, max_length=255)
    age: Optional[int] = Field(None, ge=0, le=120)
    sex: Literal["male", "female", "unknown"] = "unknown"
    preset_id: str = Field(
        "respiratory_deterioration",
        description="Built-in demo scenario: respiratory_deterioration | pneumonia_recovery | diabetes_renal",
    )
    clinical_notes: Optional[str] = None
    sync: bool = True


class SimulatorIngestResponse(BaseModel):
    """Response after hospital simulator auto-routes a case to the doctor."""

    patient_id: str
    case_run: CaseStatusResponse
    routed_sources: list[str]

