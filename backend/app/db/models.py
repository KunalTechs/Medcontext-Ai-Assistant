"""ORM database tables for MedContext AI (PostgreSQL JSONB + SQLite portable)."""

from __future__ import annotations

import uuid
from datetime import date, datetime, timezone
from typing import Optional

from sqlalchemy import (
    JSON,
    Boolean,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.session import Base

JSONVariant = JSON().with_variant(JSONB(), "postgresql")


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _uuid_str() -> str:
    return str(uuid.uuid4())


class Doctor(Base):
    """Multi-tenant clinician account."""

    __tablename__ = "doctors"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True, nullable=False)
    hashed_password: Mapped[str] = mapped_column(String(255), nullable=False)
    full_name: Mapped[str] = mapped_column(String(255), nullable=False)
    specialty: Mapped[Optional[str]] = mapped_column(String(120), nullable=True)
    hospital_name: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    role: Mapped[str] = mapped_column(String(32), default="doctor", nullable=False)
    account_tier: Mapped[str] = mapped_column(String(32), default="free", nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    patients: Mapped[list["Patient"]] = relationship(
        back_populates="doctor",
        cascade="all, delete-orphan",
    )


class Patient(Base):
    """Patient entity strictly owned by a single doctor_id tenant."""

    __tablename__ = "patients"
    __table_args__ = (
        Index("ix_patients_doctor_updated", "doctor_id", "updated_at"),
        Index("ix_patients_doctor_mrn", "doctor_id", "mrn"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    doctor_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("doctors.id", ondelete="CASCADE"), index=True, nullable=False
    )
    mrn: Mapped[Optional[str]] = mapped_column(String(64), index=True, nullable=True)
    full_name: Mapped[str] = mapped_column(String(255), nullable=False)
    age: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    sex: Mapped[str] = mapped_column(String(16), default="unknown", nullable=False)
    phone: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    clinical_summary_notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )

    doctor: Mapped["Doctor"] = relationship(back_populates="patients")
    case_runs: Mapped[list["CaseRun"]] = relationship(
        back_populates="patient",
        cascade="all, delete-orphan",
        order_by="desc(CaseRun.visit_date)",
    )


class CaseRun(Base):
    """Single multimodal clinical visit analysis run."""

    __tablename__ = "case_runs"
    __table_args__ = (
        Index("ix_case_runs_doctor_visit", "doctor_id", "visit_date"),
        Index("ix_case_runs_patient_doctor_visit", "patient_id", "doctor_id", "visit_date"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    doctor_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("doctors.id", ondelete="CASCADE"), index=True, nullable=False
    )
    patient_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("patients.id", ondelete="CASCADE"), index=True, nullable=False
    )
    status: Mapped[str] = mapped_column(String(32), default="PROCESSING", index=True, nullable=False)
    visit_date: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    # Modality availability masks [m_v, m_l, m_t]
    has_vision: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    has_labs: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    has_notes: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    # Storage keys (Local Volume or MinIO/S3)
    xray_storage_key: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    gradcam_storage_key: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    lab_pdf_storage_key: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    clinical_notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    # Structured multimodal outputs
    vision_findings: Mapped[Optional[dict]] = mapped_column(JSONVariant, nullable=True)
    diff_summary: Mapped[Optional[dict]] = mapped_column(JSONVariant, nullable=True)
    evidence_brief: Mapped[Optional[dict]] = mapped_column(JSONVariant, nullable=True)
    risk_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )

    patient: Mapped["Patient"] = relationship(back_populates="case_runs")
    lab_observations: Mapped[list["LabObservationRecord"]] = relationship(
        back_populates="case_run",
        cascade="all, delete-orphan",
    )
    audit_logs: Mapped[list["AuditLog"]] = relationship(
        back_populates="case_run",
        cascade="all, delete-orphan",
    )


class LabObservationRecord(Base):
    """Persisted normalized biomarker observation for longitudinal queries & charts."""

    __tablename__ = "lab_observations"
    __table_args__ = (
        Index("ix_lab_obs_case_doctor", "case_run_id", "doctor_id"),
        Index("ix_lab_obs_patient_doctor", "patient_id", "doctor_id"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    case_run_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("case_runs.id", ondelete="CASCADE"), index=True, nullable=False
    )
    doctor_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("doctors.id", ondelete="CASCADE"), index=True, nullable=False
    )
    patient_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("patients.id", ondelete="CASCADE"), index=True, nullable=False
    )
    test_name: Mapped[str] = mapped_column(String(128), index=True, nullable=False)
    display_name: Mapped[str] = mapped_column(String(255), nullable=False)
    raw_name: Mapped[str] = mapped_column(String(255), nullable=False)
    value: Mapped[float] = mapped_column(Float, nullable=False)
    unit: Mapped[str] = mapped_column(String(64), default="", nullable=False)
    ref_low: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    ref_high: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    flag: Mapped[str] = mapped_column(String(32), default="UNKNOWN", nullable=False)
    observed_date: Mapped[Optional[date]] = mapped_column(Date, nullable=True)
    source_page: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    extraction_method: Mapped[str] = mapped_column(String(32), default="pymupdf", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    case_run: Mapped["CaseRun"] = relationship(back_populates="lab_observations")


class AuditLog(Base):
    """Immutable clinician sign-off ledger (Approve / Edit / Flag)."""

    __tablename__ = "audit_logs"
    __table_args__ = (
        Index("ix_audit_logs_case_doctor_created", "case_run_id", "doctor_id", "created_at"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    case_run_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("case_runs.id", ondelete="CASCADE"), index=True, nullable=False
    )
    doctor_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("doctors.id", ondelete="CASCADE"), index=True, nullable=False
    )
    action: Mapped[str] = mapped_column(String(32), nullable=False)  # APPROVED | EDITED | FLAGGED
    clinician_notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    edited_payload: Mapped[Optional[dict]] = mapped_column(JSONVariant, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    case_run: Mapped["CaseRun"] = relationship(back_populates="audit_logs")
