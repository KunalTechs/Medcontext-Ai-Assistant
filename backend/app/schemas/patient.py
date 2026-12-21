"""Pydantic schemas for multi-tenant patient management and longitudinal history."""

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class PatientCreate(BaseModel):
    """Create a patient under the authenticated doctor_id."""

    full_name: str = Field(..., min_length=2, max_length=255)
    mrn: Optional[str] = Field(None, max_length=64)
    age: Optional[int] = Field(None, ge=0, le=120)
    sex: Literal["male", "female", "unknown"] = "unknown"
    phone: Optional[str] = Field(None, max_length=32)
    clinical_summary_notes: Optional[str] = None


class PatientUpdate(BaseModel):
    """Partial update fields for an owned patient."""

    full_name: Optional[str] = Field(None, min_length=2, max_length=255)
    mrn: Optional[str] = Field(None, max_length=64)
    age: Optional[int] = Field(None, ge=0, le=120)
    sex: Optional[Literal["male", "female", "unknown"]] = None
    phone: Optional[str] = Field(None, max_length=32)
    clinical_summary_notes: Optional[str] = None


class PatientResponse(BaseModel):
    """Serialized patient record."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    doctor_id: str
    mrn: Optional[str] = None
    full_name: str
    age: Optional[int] = None
    sex: str
    phone: Optional[str] = None
    clinical_summary_notes: Optional[str] = None
    created_at: datetime
    updated_at: datetime


class CaseRunSummary(BaseModel):
    """Lightweight summary of a historical visit for the patient timeline."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    status: str
    visit_date: datetime
    has_vision: bool
    has_labs: bool
    has_notes: bool
    risk_score: Optional[float] = None
    diff_counts: Optional[dict] = None


class PatientHistoryResponse(BaseModel):
    """Patient record bundled with chronological visit summaries."""

    patient: PatientResponse
    visits: list[CaseRunSummary] = Field(default_factory=list)
