"""Doctor-isolated patient CRUD and longitudinal history endpoints."""

from __future__ import annotations

import asyncio
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import delete, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.v1.cases import get_orchestrator
from app.core.security import get_current_doctor
from app.core.storage import StorageAdapter, get_storage_adapter
from app.db.models import AuditLog, CaseRun, Doctor, LabObservationRecord, Patient
from app.db.session import get_db
from app.services.orchestrator import CaseOrchestrator
from app.schemas.patient import (
    CaseRunSummary,
    PatientCreate,
    PatientHistoryResponse,
    PatientResponse,
    PatientUpdate,
)

router = APIRouter(prefix="/patients", tags=["Patients"])


async def _get_owned_patient(
    patient_id: str,
    doctor_id: str,
    db: AsyncSession,
) -> Patient:
    """Fetch a patient only if owned by the authenticated doctor_id."""
    result = await db.execute(
        select(Patient).where(
            Patient.id == patient_id,
            Patient.doctor_id == doctor_id,
        )
    )
    patient = result.scalar_one_or_none()
    if patient is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Patient not found.",
        )
    return patient


@router.post(
    "",
    response_model=PatientResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_patient(
    payload: PatientCreate,
    current_doctor: Doctor = Depends(get_current_doctor),
    db: AsyncSession = Depends(get_db),
) -> PatientResponse:
    """Create a new patient record scoped strictly to current_doctor.id."""
    patient = Patient(
        doctor_id=current_doctor.id,
        full_name=payload.full_name.strip(),
        mrn=payload.mrn.strip() if payload.mrn else None,
        age=payload.age,
        sex=payload.sex,
        phone=payload.phone.strip() if payload.phone else None,
        clinical_summary_notes=payload.clinical_summary_notes,
    )
    db.add(patient)
    await db.commit()
    await db.refresh(patient)
    return PatientResponse.model_validate(patient)


@router.get("", response_model=list[PatientResponse])
async def list_patients(
    search: Optional[str] = Query(None, max_length=120),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    current_doctor: Doctor = Depends(get_current_doctor),
    db: AsyncSession = Depends(get_db),
) -> list[PatientResponse]:
    """List patients owned by the authenticated doctor with optional name/MRN search."""
    stmt = select(Patient).where(Patient.doctor_id == current_doctor.id)
    if search and search.strip():
        pattern = f"%{search.strip()}%"
        stmt = stmt.where(
            or_(
                Patient.full_name.ilike(pattern),
                Patient.mrn.ilike(pattern),
            )
        )
    stmt = stmt.order_by(Patient.updated_at.desc()).offset(offset).limit(limit)
    result = await db.execute(stmt)
    return [PatientResponse.model_validate(p) for p in result.scalars().all()]


@router.get("/{patient_id}", response_model=PatientResponse)
async def get_patient(
    patient_id: str,
    current_doctor: Doctor = Depends(get_current_doctor),
    db: AsyncSession = Depends(get_db),
) -> PatientResponse:
    """Retrieve a single patient owned by the authenticated doctor."""
    patient = await _get_owned_patient(patient_id, current_doctor.id, db)
    return PatientResponse.model_validate(patient)


@router.patch("/{patient_id}", response_model=PatientResponse)
async def update_patient(
    patient_id: str,
    payload: PatientUpdate,
    current_doctor: Doctor = Depends(get_current_doctor),
    db: AsyncSession = Depends(get_db),
) -> PatientResponse:
    """Update demographic/clinical notes for an owned patient."""
    patient = await _get_owned_patient(patient_id, current_doctor.id, db)
    updates = payload.model_dump(exclude_unset=True)
    for field, value in updates.items():
        if isinstance(value, str) and field in {"full_name", "mrn", "phone"}:
            value = value.strip()
        setattr(patient, field, value)

    await db.commit()
    await db.refresh(patient)
    return PatientResponse.model_validate(patient)


@router.delete("/{patient_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_patient(
    patient_id: str,
    current_doctor: Doctor = Depends(get_current_doctor),
    db: AsyncSession = Depends(get_db),
    storage: StorageAdapter = Depends(get_storage_adapter),
    orchestrator: CaseOrchestrator = Depends(get_orchestrator),
) -> None:
    """Delete an owned patient, all visit records, stored files, and Qdrant history."""
    patient = await _get_owned_patient(patient_id, current_doctor.id, db)

    runs_res = await db.execute(
        select(CaseRun).where(
            CaseRun.patient_id == patient.id,
            CaseRun.doctor_id == current_doctor.id,
        )
    )
    runs = list(runs_res.scalars().all())
    case_ids = [r.id for r in runs]
    file_keys = [
        key
        for r in runs
        for key in (r.xray_storage_key, r.gradcam_storage_key, r.lab_pdf_storage_key)
        if key
    ]

    if case_ids:
        await db.execute(delete(AuditLog).where(AuditLog.case_run_id.in_(case_ids)))
    await db.execute(
        delete(LabObservationRecord).where(
            LabObservationRecord.patient_id == patient.id,
            LabObservationRecord.doctor_id == current_doctor.id,
        )
    )
    await db.execute(
        delete(CaseRun).where(
            CaseRun.patient_id == patient.id,
            CaseRun.doctor_id == current_doctor.id,
        )
    )
    await db.execute(
        delete(Patient).where(
            Patient.id == patient.id,
            Patient.doctor_id == current_doctor.id,
        )
    )
    await db.commit()

    if file_keys:
        await asyncio.gather(
            *(asyncio.to_thread(storage.delete, key) for key in file_keys),
            return_exceptions=True,
        )

    try:
        await orchestrator.ai_client.delete_patient_history(current_doctor.id, patient.id)
    except Exception:
        pass


@router.get("/{patient_id}/history", response_model=PatientHistoryResponse)
async def get_patient_history(
    patient_id: str,
    current_doctor: Doctor = Depends(get_current_doctor),
    db: AsyncSession = Depends(get_db),
) -> PatientHistoryResponse:
    """Return patient details along with chronological visit summaries."""
    patient = await _get_owned_patient(patient_id, current_doctor.id, db)
    runs_result = await db.execute(
        select(
            CaseRun.id,
            CaseRun.status,
            CaseRun.visit_date,
            CaseRun.has_vision,
            CaseRun.has_labs,
            CaseRun.has_notes,
            CaseRun.risk_score,
            CaseRun.diff_summary,
        )
        .where(
            CaseRun.patient_id == patient.id,
            CaseRun.doctor_id == current_doctor.id,
        )
        .order_by(CaseRun.visit_date.desc())
    )
    visits = [
        CaseRunSummary(
            id=row.id,
            status=row.status,
            visit_date=row.visit_date,
            has_vision=row.has_vision,
            has_labs=row.has_labs,
            has_notes=row.has_notes,
            risk_score=row.risk_score,
            diff_counts=(row.diff_summary or {}).get("counts") if row.diff_summary else None,
        )
        for row in runs_result.all()
    ]
    return PatientHistoryResponse(
        patient=PatientResponse.model_validate(patient),
        visits=visits,
    )
