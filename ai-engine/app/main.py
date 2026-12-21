"""FastAPI microservice exposing Lab, Vision, NLP/RAG, and Fusion pipelines."""

from __future__ import annotations

import base64
from datetime import date
from functools import lru_cache
import os
from pathlib import Path
from typing import Optional


def _load_root_dotenv() -> None:
    """Populate os.environ from repo-root .env when running locally outside Docker."""
    for parent in Path(__file__).resolve().parents:
        env_file = parent / ".env"
        if env_file.is_file():
            for raw_line in env_file.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                key = key.strip()
                value = value.strip().strip('"').strip("'")
                if key:
                    os.environ.setdefault(key, value)
            break


_load_root_dotenv()

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, status

from differential_module import rank_differential_hypotheses
from fusion_engine import GatedFusionModel
from lab_pipeline import (
    LabExtractionRequestContext,
    LabExtractionResponse,
    LabReportExtractor,
    Sex,
)
from nlp_rag_pipeline import (
    BioBERTEncoder,
    GroundedBriefSynthesizer,
    PatientQdrantStore,
    chunk_clinical_text,
)
from vision_pipeline import (
    CXRVisionAnalyzer,
    generate_gradcam_overlay,
    normalize_body_part,
)

from .schemas import (
    AIHealthResponse,
    DifferentialCandidateDTO,
    FusionSynthesizeRequest,
    FusionSynthesizeResponse,
    GuidelineSeedRequest,
    NLPRagRequest,
    NLPRagResponse,
    RetrievedChunkDTO,
    VisionAnalyzeResponse,
)

app = FastAPI(
    title="MedContext AI Engine",
    version="0.1.0",
    description="Multimodal Lab OCR, Chest X-Ray Grad-CAM, BioBERT/Qdrant RAG & Gated Fusion service.",
)


@lru_cache(maxsize=1)
def get_lab_extractor() -> LabReportExtractor:
    return LabReportExtractor()


@lru_cache(maxsize=1)
def get_vision_analyzer() -> CXRVisionAnalyzer:
    return CXRVisionAnalyzer()


@lru_cache(maxsize=1)
def get_biobert_encoder() -> BioBERTEncoder:
    return BioBERTEncoder()


@lru_cache(maxsize=1)
def get_qdrant_store() -> PatientQdrantStore:
    return PatientQdrantStore()


@lru_cache(maxsize=1)
def get_fusion_model() -> GatedFusionModel:
    return GatedFusionModel()


@lru_cache(maxsize=1)
def get_synthesizer() -> GroundedBriefSynthesizer:
    return GroundedBriefSynthesizer()


@app.get("/health", response_model=AIHealthResponse, tags=["System"])
def health() -> AIHealthResponse:
    """Report readiness and active ONNX vs fallback modes for all ML branches."""
    vision = get_vision_analyzer()
    biobert = get_biobert_encoder()
    fusion = get_fusion_model()
    qdrant = get_qdrant_store()
    return AIHealthResponse(
        status="ok",
        vision_mode="onnx" if vision.has_onnx_weights else "fallback",
        vision_models=vision.available_models(),
        biobert_mode="onnx" if biobert.has_onnx_weights else "fallback",
        fusion_mode="onnx" if fusion.has_onnx_weights else "fallback",
        qdrant_mode=qdrant.mode,
    )


@app.post(
    "/api/ai/v1/labs/extract",
    response_model=LabExtractionResponse,
    tags=["Lab Pipeline"],
)
async def extract_labs(
    file: UploadFile = File(...),
    patient_age: Optional[int] = Form(None),
    patient_sex: Sex = Form(Sex.UNKNOWN),
    fallback_date: Optional[date] = Form(None),
) -> LabExtractionResponse:
    """Stage 2: Extract structured, age/sex-flagged lab observations from PDF/image."""
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded lab report file is empty.",
        )

    context = LabExtractionRequestContext(
        patient_age=patient_age,
        patient_sex=patient_sex,
        fallback_date=fallback_date,
    )
    extractor = get_lab_extractor()
    return extractor.extract_bytes(
        raw_bytes,
        filename=file.filename or "report.pdf",
        context=context,
    )


@app.post(
    "/api/ai/v1/vision/analyze",
    response_model=VisionAnalyzeResponse,
    tags=["Vision Pipeline"],
)
async def analyze_xray(
    file: UploadFile = File(...),
    body_part: str = Form("chest"),
) -> VisionAnalyzeResponse:
    """Stage 3: Preprocess anatomy-routed X-Ray (PNG/JPEG/DICOM), score findings, render Grad-CAM."""
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded X-ray file is empty.",
        )

    analyzer = get_vision_analyzer()
    try:
        bp = normalize_body_part(body_part)
        prep = analyzer.preprocess_bytes(
            raw_bytes,
            filename=file.filename or "xray.png",
            body_part=bp,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    vis = analyzer.analyze(prep.tensor, prep.display_rgb, body_part=bp)
    top_idx = (
        vis.labels_order.index(vis.top_finding)
        if vis.top_finding in vis.labels_order
        else 0
    )
    png_bytes = generate_gradcam_overlay(
        display_rgb=prep.display_rgb,
        feature_map=vis.feature_map,
        classifier_weights=vis.classifier_weights,
        class_index=top_idx,
    )

    return VisionAnalyzeResponse(
        body_part=vis.body_part,
        findings=vis.findings,
        thresholds=vis.thresholds,
        flagged_findings=vis.flagged_findings,
        top_finding=vis.top_finding,
        top_probability=vis.top_probability,
        embedding_256=vis.embedding_256,
        m_v=vis.m_v,
        gradcam_png_base64=base64.b64encode(png_bytes).decode("ascii"),
        is_dicom=prep.is_dicom,
        quality_warnings=prep.quality_warnings,
        model_mode=vis.model_mode,
    )


@app.post(
    "/api/ai/v1/nlp/analyze-rag",
    response_model=NLPRagResponse,
    tags=["NLP & RAG Pipeline"],
)
def analyze_nlp_and_rag(payload: NLPRagRequest) -> NLPRagResponse:
    """Stage 4: Encode clinical notes via BioBERT and query/upsert patient-scoped Qdrant."""
    encoder = get_biobert_encoder()
    store = get_qdrant_store()

    note_text = payload.clinical_notes.strip()
    enc = encoder.encode(note_text)

    # Retrieve prior patient history BEFORE upserting current visit chunks to avoid self-echo
    history_chunks: list[RetrievedChunkDTO] = []
    guideline_chunks: list[RetrievedChunkDTO] = []

    if enc.m_t == 1:
        history = store.search_patient_history(
            doctor_id=payload.doctor_id,
            patient_id=payload.patient_id,
            query_vector=enc.embedding_768,
            limit=payload.top_k_history,
        )
        history_chunks = [
            RetrievedChunkDTO(
                chunk_id=c.chunk_id,
                text=c.text,
                score=c.score,
                source_label=c.source_label,
                visit_date=c.visit_date,
                chunk_type=c.chunk_type,
            )
            for c in history
        ]

        if payload.top_k_guidelines > 0:
            guidelines = store.search_guidelines(
                query_vector=enc.embedding_768,
                limit=payload.top_k_guidelines,
            )
            guideline_chunks = [
                RetrievedChunkDTO(
                    chunk_id=c.chunk_id,
                    text=c.text,
                    score=c.score,
                    source_label=c.source_label,
                    visit_date=c.visit_date,
                    chunk_type=c.chunk_type,
                )
                for c in guidelines
            ]

        visit_label = f"[Note: {payload.visit_date}]" if payload.visit_date else "[Note: Current]"
        for idx, chunk in enumerate(chunk_clinical_text(note_text)):
            chunk_vec = encoder.encode(chunk).embedding_768
            store.upsert_patient_chunk(
                doctor_id=payload.doctor_id,
                patient_id=payload.patient_id,
                case_id=payload.case_id,
                text=chunk,
                vector=chunk_vec,
                source_label=visit_label,
                visit_date=payload.visit_date,
                chunk_type="clinical_note",
                chunk_index=idx,
            )

    if payload.event_summary and payload.event_summary.strip():
        event_text = payload.event_summary.strip()
        event_vec = encoder.encode(event_text).embedding_768
        event_label = (
            f"[Visit Summary: {payload.visit_date}]"
            if payload.visit_date
            else "[Visit Summary]"
        )
        store.upsert_patient_chunk(
            doctor_id=payload.doctor_id,
            patient_id=payload.patient_id,
            case_id=payload.case_id,
            text=event_text,
            vector=event_vec,
            source_label=event_label,
            visit_date=payload.visit_date,
            chunk_type="event_summary",
            chunk_index=0,
        )

    return NLPRagResponse(
        embedding_768=enc.embedding_768,
        m_t=enc.m_t,
        present_entities=enc.present_entities,
        negated_entities=enc.negated_entities,
        patient_history_chunks=history_chunks,
        guideline_chunks=guideline_chunks,
        model_mode=enc.model_mode,
    )


@app.delete(
    "/api/ai/v1/nlp/patient/{doctor_id}/{patient_id}",
    tags=["NLP & RAG Pipeline"],
)
def delete_patient_vectors(doctor_id: str, patient_id: str) -> dict[str, str]:
    """Remove all patient-scoped BioBERT chunks from Qdrant."""
    store = get_qdrant_store()
    store.delete_patient_history(doctor_id=doctor_id, patient_id=patient_id)
    return {"status": "deleted", "patient_id": patient_id}


@app.post(
    "/api/ai/v1/fusion/synthesize",
    response_model=FusionSynthesizeResponse,
    tags=["Fusion & Brief Synthesis"],
)
async def fuse_and_synthesize(
    payload: FusionSynthesizeRequest,
) -> FusionSynthesizeResponse:
    """Stages 5 & 7: Fuse embeddings with masks and generate source-cited clinical brief."""
    fusion = get_fusion_model()
    synthesizer = get_synthesizer()

    critical_count = sum(
        1
        for lab in payload.labs
        if str(lab.get("flag", "")).upper() in {"CRITICAL_LOW", "CRITICAL_HIGH"}
    )
    abnormal_count = sum(
        1
        for lab in payload.labs
        if str(lab.get("flag", "")).upper() in {"LOW", "HIGH", "CRITICAL_LOW", "CRITICAL_HIGH"}
    )

    vision_top_prob = payload.vision_top_prob
    if vision_top_prob is None and payload.vision_findings:
        vision_top_prob = max(float(v) for v in payload.vision_findings.values())

    fusion_out = fusion.predict(
        z_v=payload.z_v,
        z_t=payload.z_t,
        m_v=payload.m_v,
        m_t=payload.m_t,
        critical_lab_count=critical_count,
        abnormal_lab_count=abnormal_count,
        body_part=payload.body_part,
        vision_top_prob=vision_top_prob,
    )

    brief = await synthesizer.synthesize(payload.model_dump())

    hypotheses = rank_differential_hypotheses(
        labs=payload.labs,
        vision_findings=payload.vision_findings,
        present_entities=payload.present_entities,
        negated_entities=payload.negated_entities,
        enabled=payload.enable_differential_module,
    )

    return FusionSynthesizeResponse(
        calibrated_score=fusion_out.risk_profile.calibrated_score,
        risk_tier=fusion_out.risk_profile.risk_tier,
        vision_gate=fusion_out.vision_gate,
        text_gate=fusion_out.text_gate,
        modality_mask=fusion_out.modality_mask,
        fusion_model_mode=fusion_out.model_mode,
        fused_findings=fusion_out.fused_findings,
        brief=brief,
        differential_hypotheses=[
            DifferentialCandidateDTO(
                condition=h.condition,
                confidence_band=h.confidence_band,
                supporting=h.supporting,
                contradicting=h.contradicting,
            )
            for h in hypotheses
        ],
    )


@app.post("/api/ai/v1/guidelines/seed", tags=["NLP & RAG Pipeline"])
def seed_guideline(payload: GuidelineSeedRequest) -> dict:
    """Chunk and index a public WHO/ICMR reference passage into Qdrant."""
    encoder = get_biobert_encoder()
    store = get_qdrant_store()
    chunks = chunk_clinical_text(payload.text)
    for idx, chunk in enumerate(chunks):
        vec = encoder.encode(chunk).embedding_768
        store.upsert_guideline_chunk(
            guideline_id=payload.guideline_id,
            chunk_index=idx,
            text=chunk,
            vector=vec,
            source_label=payload.source_label,
        )
    return {"guideline_id": payload.guideline_id, "chunks_indexed": len(chunks)}
