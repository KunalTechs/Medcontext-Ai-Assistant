"""Hospital HMS / RIS-PACS / LIS webhook simulator for live OPD & viva demos.

Generates valid synthetic digital Lab PDFs and Chest X-ray PNGs using pure
Python stdlib (zero heavy imaging/PDF libraries required inside backend container)
and routes them through the exact production CaseOrchestrator pipeline.
"""

from __future__ import annotations

import asyncio
from functools import lru_cache
import struct
import uuid
import zlib
from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.v1.cases import get_orchestrator
from app.core.security import get_current_doctor
from app.core.storage import StorageAdapter, get_storage_adapter
from app.db.models import CaseRun, Doctor, Patient
from app.db.session import get_db
from app.schemas.case import (
    CaseStatusResponse,
    SimulatorIngestRequest,
    SimulatorIngestResponse,
)
from app.services.orchestrator import CaseOrchestrator

router = APIRouter(prefix="/simulator", tags=["Hospital Simulator"])

_PRESETS: dict[str, dict[str, Any]] = {
    "respiratory_deterioration": {
        "title": "Acute Cardiopulmonary Deterioration",
        "description": "Simulates LIS elevated WBC/CRP/Creatinine + RIS/PACS hazy lower zone CXR + OPD notes.",
        "notes": "Patient reports worsening cough and dyspnea over 3 days with mild orthopnea; denies fever.",
        "lab_rows": [
            ("Hemoglobin (Hb)", "9.8", "g/dL", "13.0 - 17.0"),
            ("Total Leukocyte Count (TLC)", "15800", "cells/cumm", "4000 - 11000"),
            ("Serum Creatinine", "1.9", "mg/dL", "0.7 - 1.3"),
            ("Serum Potassium (K+)", "5.7", "mmol/L", "3.5 - 5.1"),
            ("C-Reactive Protein (CRP)", "68", "mg/L", "0 - 5"),
        ],
        "xray_pattern": "effusion",
    },
    "pneumonia_recovery": {
        "title": "Improving Pneumonia Follow-Up",
        "description": "Simulates resolving leukocytosis and normalized labs on follow-up visit.",
        "notes": "Follow-up after antibiotics; cough reduced, no dyspnea, no fever.",
        "lab_rows": [
            ("Hemoglobin (Hb)", "12.8", "g/dL", "12.0 - 15.5"),
            ("Total Leukocyte Count (TLC)", "8400", "cells/cumm", "4000 - 11000"),
            ("C-Reactive Protein (CRP)", "4.2", "mg/L", "0 - 5"),
            ("Serum Creatinine", "0.9", "mg/dL", "0.6 - 1.1"),
        ],
        "xray_pattern": "clear",
    },
    "diabetes_renal": {
        "title": "Uncontrolled Diabetes & Renal Alert",
        "description": "Simulates LIS critical hyperglycemia + hyperkalemia with no X-ray uploaded.",
        "notes": "Follow-up for fatigue and diabetes; denies chest pain or dyspnea.",
        "lab_rows": [
            ("Fasting Blood Sugar", "415", "mg/dL", "70 - 99"),
            ("HbA1c", "10.4", "%", "4.0 - 5.6"),
            ("Serum Creatinine", "2.6", "mg/dL", "0.7 - 1.3"),
            ("Serum Potassium (K+)", "6.2", "mmol/L", "3.5 - 5.1"),
        ],
        "xray_pattern": None,
    },
}


def _build_minimal_pdf(title: str, report_date: str, rows: list[tuple[str, str, str, str]]) -> bytes:
    """Create a valid single-page PDF with coordinate-aligned table columns in pure stdlib."""
    def _esc(text: str) -> str:
        return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    commands = [
        "BT",
        "/F1 12 Tf",
        f"40 780 Td ({_esc(title)}) Tj",
        "/F1 10 Tf",
        f"0 -22 Td (Report Date: {_esc(report_date)}) Tj",
        "0 -24 Td (Test Name) Tj",
        "220 0 Td (Value) Tj",
        "90 0 Td (Unit) Tj",
        "95 0 Td (Ref Range) Tj",
        "-405 -18 Td",
    ]
    for name, val, unit, ref in rows:
        commands.extend(
            [
                f"0 -20 Td ({_esc(name)}) Tj",
                f"220 0 Td ({_esc(val)}) Tj",
                f"90 0 Td ({_esc(unit)}) Tj",
                f"95 0 Td ({_esc(ref)}) Tj",
                "-405 0 Td",
            ]
        )
    commands.append("ET")
    stream_bytes = "\n".join(commands).encode("latin-1")

    objects = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        (
            b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >> endobj\n"
        ),
        b"4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
        (
            f"5 0 obj << /Length {len(stream_bytes)} >>\nstream\n".encode("ascii")
            + stream_bytes
            + b"\nendstream endobj\n"
        ),
    ]

    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(pdf))
        pdf.extend(obj)

    xref_offset = len(pdf)
    pdf.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets[1:]:
        pdf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    pdf.extend(
        f"trailer << /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n".encode(
            "ascii"
        )
    )
    return bytes(pdf)


@lru_cache(maxsize=4)
def _build_minimal_xray_png(pattern: str = "effusion", size: int = 224) -> bytes:
    """Create a valid synthetic grayscale chest X-ray PNG in pure stdlib (zlib + struct)."""
    rows = bytearray()
    cx = size // 2
    for y in range(size):
        rows.append(0)  # PNG filter type 0
        for x in range(size):
            val = 28
            # Simulated lung cavities
            if 35 <= y <= 185 and (25 <= x <= cx - 18 or cx + 18 <= x <= size - 25):
                val = 92
            # Central mediastinum / spine
            if 40 <= y <= 195 and cx - 18 < x < cx + 18:
                val = 195
            # Simulated lower-zone opacity if effusion preset
            if pattern == "effusion" and y >= 145 and x >= cx + 20:
                val = 165
            rows.append(val)

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", crc)

    ihdr = struct.pack("!IIBBBBB", size, size, 8, 0, 0, 0, 0)
    idat = zlib.compress(bytes(rows), level=6)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


@router.get("/presets")
async def list_simulator_presets() -> list[dict[str, str]]:
    """Return available HMS/RIS/LIS clinical simulation scenarios."""
    return [
        {
            "preset_id": key,
            "title": val["title"],
            "description": val["description"],
        }
        for key, val in _PRESETS.items()
    ]


@router.post(
    "/ingest",
    response_model=SimulatorIngestResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def simulate_hospital_ingest(
    payload: SimulatorIngestRequest,
    background_tasks: BackgroundTasks,
    current_doctor: Doctor = Depends(get_current_doctor),
    db: AsyncSession = Depends(get_db),
    storage: StorageAdapter = Depends(get_storage_adapter),
    orchestrator: CaseOrchestrator = Depends(get_orchestrator),
) -> SimulatorIngestResponse:
    """Simulate HMS registration + RIS/PACS X-ray + LIS lab PDF auto-routed to current doctor."""
    preset = _PRESETS.get(payload.preset_id)
    if preset is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unknown simulator preset '{payload.preset_id}'.",
        )

    # HMS: match existing patient by MRN under this doctor, or register automatically
    pat_res = await db.execute(
        select(Patient).where(
            Patient.doctor_id == current_doctor.id,
            Patient.mrn == payload.mrn.strip(),
        )
    )
    patient = pat_res.scalar_one_or_none()
    if patient is None:
        patient = Patient(
            doctor_id=current_doctor.id,
            mrn=payload.mrn.strip(),
            full_name=payload.patient_name.strip(),
            age=payload.age,
            sex=payload.sex,
        )
        db.add(patient)
        await db.commit()
        await db.refresh(patient)

    case_id = str(uuid.uuid4())
    now = datetime.now(timezone.utc)
    routed_sources = ["HMS_REGISTRATION", "LIS_LAB_FEED"]

    lab_pdf_bytes = _build_minimal_pdf(
        title=f"LIS AUTOMATED FEED - {preset['title']}",
        report_date=now.date().isoformat(),
        rows=preset["lab_rows"],
    )
    target_lab_key = f"cases/{current_doctor.id}/{patient.id}/{case_id}/lab_report.pdf"
    save_coros: list[tuple[str, Any]] = [
        ("lab", asyncio.to_thread(storage.save_bytes, target_lab_key, lab_pdf_bytes))
    ]

    if preset.get("xray_pattern"):
        routed_sources.append("RIS_PACS_XRAY")
        xray_bytes = _build_minimal_xray_png(pattern=preset["xray_pattern"])
        target_xray_key = f"cases/{current_doctor.id}/{patient.id}/{case_id}/xray.png"
        save_coros.append(("xray", asyncio.to_thread(storage.save_bytes, target_xray_key, xray_bytes)))

    saved_keys = await asyncio.gather(*(coro for _, coro in save_coros))
    lab_key = saved_keys[0]
    xray_key = saved_keys[1] if len(saved_keys) > 1 else None

    notes = (payload.clinical_notes or preset["notes"]).strip()
    routed_sources.append("OPD_CLINICAL_NOTES")

    case_run = CaseRun(
        id=case_id,
        doctor_id=current_doctor.id,
        patient_id=patient.id,
        status="PROCESSING",
        visit_date=now,
        has_vision=bool(xray_key),
        has_labs=True,
        has_notes=bool(notes),
        xray_storage_key=xray_key,
        lab_pdf_storage_key=lab_key,
        clinical_notes=notes,
    )
    db.add(case_run)
    await db.commit()
    await db.refresh(case_run)

    if payload.sync:
        await orchestrator.process_case_run(case_run.id)
        await db.refresh(case_run)
    else:
        background_tasks.add_task(orchestrator.process_case_run, case_run.id)

    return SimulatorIngestResponse(
        patient_id=patient.id,
        case_run=CaseStatusResponse.model_validate(case_run),
        routed_sources=routed_sources,
    )
