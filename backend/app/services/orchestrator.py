"""Asynchronous 8-stage Multimodal Case Orchestrator.

Coordinates parallel Lab, Vision, and NLP/RAG branches, persists normalized lab
observations, runs the Longitudinal Diff Engine against the patient's prior visit,
and invokes Gated Fusion + Grounded Brief Synthesis.
"""

from __future__ import annotations

import asyncio
import base64
import logging
from datetime import date, datetime
from pathlib import Path
from typing import Any, Callable, Optional

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.storage import StorageAdapter, get_storage_adapter
from app.db.models import CaseRun, LabObservationRecord, Patient
from app.db.session import AsyncSessionLocal
from app.schemas.case import ImagingFindingSnapshot, LabObservationSnapshot
from app.services.ai_client import AIEngineClient, get_shared_ai_client
from app.services.longitudinal_diff import LongitudinalDiffEngine

logger = logging.getLogger(__name__)


class CaseOrchestrator:
    """Runs multimodal visit branches concurrently with graceful degradation."""

    def __init__(
        self,
        ai_client: Optional[AIEngineClient] = None,
        storage: Optional[StorageAdapter] = None,
        diff_engine: Optional[LongitudinalDiffEngine] = None,
        session_factory: Callable[[], AsyncSession] = AsyncSessionLocal,
    ) -> None:
        self.ai_client = ai_client or get_shared_ai_client()
        self.storage = storage or get_storage_adapter()
        self.diff_engine = diff_engine or LongitudinalDiffEngine()
        self.session_factory = session_factory

    async def process_case_run(self, case_run_id: str) -> None:
        """Execute Phases A -> B -> C for a queued CaseRun inside its own DB session."""
        async with self.session_factory() as db:
            case_res = await db.execute(select(CaseRun).where(CaseRun.id == case_run_id))
            case_run = case_res.scalar_one_or_none()
            if case_run is None:
                return

            patient_res = await db.execute(
                select(Patient).where(
                    Patient.id == case_run.patient_id,
                    Patient.doctor_id == case_run.doctor_id,
                )
            )
            patient = patient_res.scalar_one_or_none()
            if patient is None:
                case_run.status = "FAILED"
                case_run.error_message = "Associated patient record not found."
                await db.commit()
                return

            try:
                await self._execute_pipeline(db, case_run, patient)
            except Exception as exc:
                logger.exception("Unhandled error processing case_run %s", case_run_id)
                await db.rollback()
                case_res = await db.execute(select(CaseRun).where(CaseRun.id == case_run_id))
                failed_case = case_res.scalar_one_or_none()
                if failed_case is not None:
                    failed_case.status = "FAILED"
                    failed_case.error_message = f"Pipeline error: {exc}"
                    await db.commit()

    async def _execute_pipeline(
        self,
        db: AsyncSession,
        case_run: CaseRun,
        patient: Patient,
    ) -> None:
        settings = get_settings()
        branch_errors: dict[str, str] = {}
        attempted_branches = 0
        body_part = str((case_run.vision_findings or {}).get("body_part") or "chest").strip().lower()

        # ------------------------------------------------------------------
        # Phase A: Load stored artifacts off-thread & dispatch branches concurrently
        # ------------------------------------------------------------------
        read_tasks: dict[str, Any] = {}
        if case_run.has_labs and case_run.lab_pdf_storage_key:
            read_tasks["labs"] = asyncio.to_thread(
                self.storage.read_bytes, case_run.lab_pdf_storage_key
            )
        if case_run.has_vision and case_run.xray_storage_key:
            read_tasks["vision"] = asyncio.to_thread(
                self.storage.read_bytes, case_run.xray_storage_key
            )

        file_bytes_map: dict[str, bytes] = {}
        if read_tasks:
            r_keys = list(read_tasks.keys())
            r_outcomes = await asyncio.gather(*read_tasks.values(), return_exceptions=True)
            for r_key, r_out in zip(r_keys, r_outcomes):
                if isinstance(r_out, Exception):
                    attempted_branches += 1
                    branch_errors[r_key] = f"Storage read failed: {r_out}"
                else:
                    file_bytes_map[r_key] = r_out

        tasks: dict[str, Any] = {}

        if "labs" in file_bytes_map and case_run.lab_pdf_storage_key:
            attempted_branches += 1
            lab_name = Path(case_run.lab_pdf_storage_key).name
            tasks["labs"] = self.ai_client.extract_labs(
                file_bytes=file_bytes_map["labs"],
                filename=lab_name,
                patient_age=patient.age,
                patient_sex=patient.sex,
                fallback_date=case_run.visit_date.date(),
            )

        if "vision" in file_bytes_map and case_run.xray_storage_key:
            attempted_branches += 1
            xray_name = Path(case_run.xray_storage_key).name
            tasks["vision"] = self.ai_client.analyze_xray(
                file_bytes=file_bytes_map["vision"],
                filename=xray_name,
                body_part=body_part,
            )

        if case_run.has_notes and case_run.clinical_notes:
            attempted_branches += 1
            tasks["nlp"] = self.ai_client.analyze_nlp_rag(
                doctor_id=case_run.doctor_id,
                patient_id=case_run.patient_id,
                case_id=case_run.id,
                clinical_notes=case_run.clinical_notes,
                visit_date=case_run.visit_date.date().isoformat(),
            )

        results: dict[str, Any] = {}
        if tasks:
            keys = list(tasks.keys())
            gathered = await asyncio.gather(*tasks.values(), return_exceptions=True)
            for key, outcome in zip(keys, gathered):
                if isinstance(outcome, Exception):
                    branch_errors[key] = str(outcome)
                else:
                    results[key] = outcome

        if attempted_branches > 0 and len(branch_errors) == attempted_branches:
            case_run.status = "FAILED"
            case_run.error_message = "; ".join(f"{k}: {v}" for k, v in branch_errors.items())
            await db.commit()
            return

        # ------------------------------------------------------------------
        # Phase B: Persist labs, save Grad-CAM PNG, compute Longitudinal Diff
        # ------------------------------------------------------------------
        current_labs: list[LabObservationSnapshot] = []
        raw_labs_dicts: list[dict[str, Any]] = []
        if "labs" in results:
            for item in results["labs"].get("observations", []):
                obs_date = self._parse_date(item.get("observed_date"))
                db_obs = LabObservationRecord(
                    case_run_id=case_run.id,
                    doctor_id=case_run.doctor_id,
                    patient_id=case_run.patient_id,
                    test_name=item["test_name"],
                    display_name=item.get("display_name", item["test_name"]),
                    raw_name=item.get("raw_name", item["test_name"]),
                    value=float(item["value"]),
                    unit=item.get("unit", ""),
                    ref_low=item.get("ref_low"),
                    ref_high=item.get("ref_high"),
                    flag=item.get("flag", "UNKNOWN"),
                    observed_date=obs_date,
                    source_page=int(item.get("source_page", 1)),
                    extraction_method=item.get("extraction_method", "pymupdf"),
                )
                db.add(db_obs)
                snap = LabObservationSnapshot(
                    test_name=db_obs.test_name,
                    display_name=db_obs.display_name,
                    value=db_obs.value,
                    unit=db_obs.unit,
                    ref_low=db_obs.ref_low,
                    ref_high=db_obs.ref_high,
                    flag=db_obs.flag,
                    observed_date=db_obs.observed_date,
                    source_page=db_obs.source_page,
                )
                current_labs.append(snap)
                raw_labs_dicts.append(item)

        current_imaging: list[ImagingFindingSnapshot] = []
        z_v: Optional[list[float]] = None
        m_v = 0
        vision_findings_map: dict[str, float] = {}
        vision_payload: Optional[dict[str, Any]] = None

        if "vision" in results:
            vis = results["vision"]
            body_part = str(vis.get("body_part") or body_part)
            thresholds = {
                str(k): float(v) for k, v in (vis.get("thresholds") or {}).items()
            }
            vision_findings_map = {
                str(k): float(v) for k, v in (vis.get("findings") or {}).items()
            }
            z_v = vis.get("embedding_256")
            m_v = int(vis.get("m_v", 1))
            if vis.get("gradcam_png_base64"):
                png_bytes = base64.b64decode(vis["gradcam_png_base64"])
                gradcam_key = (
                    f"cases/{case_run.doctor_id}/{case_run.patient_id}/{case_run.id}/gradcam.png"
                )
                case_run.gradcam_storage_key = await asyncio.to_thread(
                    self.storage.save_bytes, gradcam_key, png_bytes
                )

            vision_payload = {
                "body_part": body_part,
                "findings": vision_findings_map,
                "thresholds": thresholds,
                "flagged_findings": vis.get("flagged_findings", []),
                "top_finding": vis.get("top_finding"),
                "top_probability": vis.get("top_probability"),
                "quality_warnings": vis.get("quality_warnings", []),
                "is_dicom": vis.get("is_dicom", False),
                "model_mode": vis.get("model_mode", "fallback"),
            }
            for fname, prob in vision_findings_map.items():
                current_imaging.append(
                    ImagingFindingSnapshot(
                        finding_name=fname,
                        probability=prob,
                        threshold=thresholds.get(fname, 0.5),
                        observed_date=case_run.visit_date.date(),
                    )
                )

        # Query patient's most recent completed prior CaseRun for longitudinal comparison
        prior_res = await db.execute(
            select(CaseRun)
            .where(
                CaseRun.patient_id == case_run.patient_id,
                CaseRun.doctor_id == case_run.doctor_id,
                CaseRun.id != case_run.id,
                CaseRun.status.in_(["COMPLETED", "PARTIAL_SUCCESS"]),
            )
            .order_by(CaseRun.visit_date.desc())
            .limit(1)
        )
        prior_case = prior_res.scalar_one_or_none()

        prior_labs: list[LabObservationSnapshot] = []
        prior_imaging: list[ImagingFindingSnapshot] = []
        if prior_case is not None:
            prior_obs_res = await db.execute(
                select(LabObservationRecord).where(
                    LabObservationRecord.case_run_id == prior_case.id,
                    LabObservationRecord.doctor_id == case_run.doctor_id,
                )
            )
            prior_labs = [
                LabObservationSnapshot(
                    test_name=rec.test_name,
                    display_name=rec.display_name,
                    value=rec.value,
                    unit=rec.unit,
                    ref_low=rec.ref_low,
                    ref_high=rec.ref_high,
                    flag=rec.flag,
                    observed_date=rec.observed_date,
                    source_page=rec.source_page,
                )
                for rec in prior_obs_res.scalars().all()
            ]
            prior_vis_obj = prior_case.vision_findings or {}
            prior_bp = str(prior_vis_obj.get("body_part") or "chest").strip().lower()
            prior_vis = prior_vis_obj.get("findings") or {}
            prior_thresholds = prior_vis_obj.get("thresholds") or {}
            if prior_bp == body_part:
                prior_imaging = [
                    ImagingFindingSnapshot(
                        finding_name=str(k),
                        probability=float(v),
                        threshold=float(prior_thresholds.get(str(k), 0.5)),
                        observed_date=prior_case.visit_date.date(),
                    )
                    for k, v in prior_vis.items()
                ]

        diff_result = self.diff_engine.compute(
            patient_id=case_run.patient_id,
            current_labs=current_labs,
            prior_labs=prior_labs,
            current_imaging=current_imaging,
            prior_imaging=prior_imaging,
            prior_case_id=prior_case.id if prior_case else None,
            prior_visit_date=prior_case.visit_date if prior_case else None,
            current_visit_date=case_run.visit_date,
        )
        diff_dict = diff_result.model_dump(mode="json")

        # ------------------------------------------------------------------
        # Phase C: Gated Fusion + Grounded Clinical Brief Synthesis
        # ------------------------------------------------------------------
        nlp_data = results.get("nlp") or {}
        z_t: Optional[list[float]] = nlp_data.get("embedding_768") or nlp_data.get("embedding_256")
        m_t = int(nlp_data.get("m_t", 0))

        fusion_request = {
            "body_part": body_part,
            "z_v": z_v,
            "z_t": z_t,
            "m_v": m_v,
            "m_t": m_t,
            "labs": raw_labs_dicts,
            "vision_findings": vision_findings_map,
            "vision_top_prob": (vision_payload or {}).get("top_probability"),
            "diff_summary": diff_dict,
            "present_entities": nlp_data.get("present_entities", []),
            "negated_entities": nlp_data.get("negated_entities", []),
            "patient_history_chunks": nlp_data.get("patient_history_chunks", []),
            "guideline_chunks": nlp_data.get("guideline_chunks", []),
            "enable_differential_module": settings.ENABLE_DIFFERENTIAL_MODULE,
        }

        try:
            fusion_res = await self.ai_client.fuse_and_synthesize(fusion_request)
            case_run.risk_score = float(fusion_res.get("calibrated_score", 0.0))
            brief = dict(fusion_res.get("brief") or {})
            brief["body_part"] = body_part
            brief["risk_tier"] = fusion_res.get("risk_tier")
            brief["vision_gate"] = fusion_res.get("vision_gate")
            brief["text_gate"] = fusion_res.get("text_gate")
            brief["modality_mask"] = fusion_res.get("modality_mask")
            brief["fusion_model_mode"] = fusion_res.get("fusion_model_mode")
            brief["fused_findings"] = fusion_res.get("fused_findings", {})
            brief["present_entities"] = nlp_data.get("present_entities", [])
            brief["negated_entities"] = nlp_data.get("negated_entities", [])
            brief["patient_history_chunks"] = nlp_data.get("patient_history_chunks", [])
            brief["guideline_chunks"] = nlp_data.get("guideline_chunks", [])
            brief["differential_hypotheses"] = fusion_res.get("differential_hypotheses", [])
            brief["branch_errors"] = branch_errors
            case_run.evidence_brief = brief
        except Exception as exc:
            branch_errors["fusion"] = str(exc)
            case_run.evidence_brief = {
                "clinical_summary": "Multimodal extraction completed; brief synthesis failed.",
                "branch_errors": branch_errors,
            }

        case_run.vision_findings = (
            vision_payload
            if vision_payload is not None
            else ({"body_part": body_part} if case_run.has_vision else None)
        )
        case_run.diff_summary = diff_dict
        case_run.error_message = (
            "; ".join(f"{k}: {v}" for k, v in branch_errors.items())
            if branch_errors
            else None
        )
        case_run.status = "PARTIAL_SUCCESS" if branch_errors else "COMPLETED"
        await db.commit()

    @staticmethod
    def _parse_date(raw: Any) -> Optional[date]:
        if isinstance(raw, date) and not isinstance(raw, datetime):
            return raw
        if isinstance(raw, str) and raw.strip():
            try:
                return date.fromisoformat(raw.strip()[:10])
            except ValueError:
                return None
        return None
