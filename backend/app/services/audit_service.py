"""Immutable clinician review & sign-off ledger service (Stage 8)."""

from __future__ import annotations

from typing import Any, Optional

from fastapi import HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import AuditLog, CaseRun

_VALID_ACTIONS = {"APPROVED", "EDITED", "FLAGGED"}


class AuditService:
    """Appends immutable clinician sign-off actions to audit_logs."""

    @staticmethod
    async def record_signoff(
        db: AsyncSession,
        case_run_id: str,
        doctor_id: str,
        action: str,
        clinician_notes: Optional[str] = None,
        edited_payload: Optional[dict[str, Any]] = None,
    ) -> AuditLog:
        normalized_action = action.strip().upper()
        if normalized_action not in _VALID_ACTIONS:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid sign-off action '{action}'. Must be one of {sorted(_VALID_ACTIONS)}.",
            )

        case_res = await db.execute(
            select(CaseRun).where(
                CaseRun.id == case_run_id,
                CaseRun.doctor_id == doctor_id,
            )
        )
        case_run = case_res.scalar_one_or_none()
        if case_run is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Case run not found.",
            )

        entry = AuditLog(
            case_run_id=case_run.id,
            doctor_id=doctor_id,
            action=normalized_action,
            clinician_notes=clinician_notes.strip() if clinician_notes else None,
            edited_payload=edited_payload,
        )
        db.add(entry)
        await db.commit()
        await db.refresh(entry)
        return entry

    @staticmethod
    async def list_for_case(
        db: AsyncSession,
        case_run_id: str,
        doctor_id: str,
    ) -> list[AuditLog]:
        result = await db.execute(
            select(AuditLog)
            .where(
                AuditLog.case_run_id == case_run_id,
                AuditLog.doctor_id == doctor_id,
            )
            .order_by(AuditLog.created_at.desc())
        )
        return list(result.scalars().all())
