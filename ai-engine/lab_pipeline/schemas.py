"""Pydantic schemas for the deterministic Lab Report Pipeline."""

from datetime import date
from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field


class LabFlag(str, Enum):
    """Clinical severity classification for a lab observation."""

    NORMAL = "NORMAL"
    LOW = "LOW"
    HIGH = "HIGH"
    CRITICAL_LOW = "CRITICAL_LOW"
    CRITICAL_HIGH = "CRITICAL_HIGH"
    UNKNOWN = "UNKNOWN"


class Sex(str, Enum):
    """Biological sex used for sex-stratified reference ranges."""

    MALE = "male"
    FEMALE = "female"
    UNKNOWN = "unknown"


class ExtractionMethod(str, Enum):
    """How a lab row was extracted from the source document."""

    PYMUPDF = "pymupdf"
    OCR = "ocr"
    IMAGE_OCR = "image_ocr"


class LabObservation(BaseModel):
    """Single normalized biomarker reading extracted from a lab report."""

    test_name: str = Field(..., description="Canonical biomarker identifier (e.g., hemoglobin)")
    display_name: str = Field(..., description="Human-readable canonical display name")
    raw_name: str = Field(..., description="Original test label as printed on the report")
    value: float = Field(..., description="Numeric value normalized to canonical unit")
    raw_value: str = Field(..., description="Original value token from the report")
    unit: str = Field("", description="Canonical unit after normalization")
    raw_unit: str = Field("", description="Original unit token from the report")
    ref_low: Optional[float] = Field(None, description="Lower bound of normal range")
    ref_high: Optional[float] = Field(None, description="Upper bound of normal range")
    ref_range_text: Optional[str] = Field(None, description="Formatted reference interval")
    observed_date: Optional[date] = Field(None, description="Report or sample collection date")
    flag: LabFlag = Field(LabFlag.UNKNOWN, description="Deterministic out-of-range flag")
    flag_source: Literal["rule_engine", "report_range", "unknown"] = Field(
        "unknown",
        description="Whether classification used built-in clinical rules or parsed PDF range",
    )
    extraction_method: ExtractionMethod
    source_page: int = Field(..., ge=1, description="1-based page number for source citation")
    confidence: float = Field(1.0, ge=0.0, le=1.0)
    is_canonical: bool = Field(True, description="True if test matched canonical biomarker dictionary")


class LabExtractionRequestContext(BaseModel):
    """Optional patient demographics and metadata supplied by the caller."""

    patient_age: Optional[int] = Field(None, ge=0, le=120)
    patient_sex: Sex = Field(Sex.UNKNOWN)
    fallback_date: Optional[date] = None


class LabExtractionResponse(BaseModel):
    """Complete structured output from a lab report PDF or image."""

    report_date: Optional[date] = None
    patient_age: Optional[int] = None
    patient_sex: Sex = Sex.UNKNOWN
    total_pages: int = Field(..., ge=1)
    ocr_pages: list[int] = Field(default_factory=list)
    observations: list[LabObservation] = Field(default_factory=list)
    abnormal_count: int = 0
    critical_count: int = 0
    unparsed_lines: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
