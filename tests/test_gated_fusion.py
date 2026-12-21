"""Automated tests for Vision, BioBERT/RAG, Gated Fusion, Calibration, and AI Engine API."""

from __future__ import annotations

import base64
import importlib.util
import io
import sys
from pathlib import Path

import numpy as np
import pytest
from httpx import ASGITransport, AsyncClient
from PIL import Image, ImageDraw

from differential_module import rank_differential_hypotheses
from fusion_engine import GatedFusionModel, TemperatureCalibrator
from nlp_rag_pipeline import BioBERTEncoder, GroundedBriefSynthesizer
from vision_pipeline import CXRVisionAnalyzer, generate_gradcam_overlay, preprocess_xray_bytes


def _load_ai_engine_fastapi_app():
    """Load ai-engine/app/main.py under an isolated package alias to avoid backend/app collision."""
    ai_app_dir = Path(__file__).resolve().parent.parent / "ai-engine" / "app"
    pkg_name = "ai_engine_app"
    if pkg_name not in sys.modules:
        pkg_spec = importlib.util.spec_from_file_location(
            pkg_name,
            ai_app_dir / "__init__.py",
            submodule_search_locations=[str(ai_app_dir)],
        )
        pkg_mod = importlib.util.module_from_spec(pkg_spec)
        sys.modules[pkg_name] = pkg_mod
        pkg_spec.loader.exec_module(pkg_mod)

    mod_name = f"{pkg_name}.main"
    if mod_name not in sys.modules:
        spec = importlib.util.spec_from_file_location(mod_name, ai_app_dir / "main.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[mod_name].app


def _make_synthetic_xray_png() -> bytes:
    img = Image.new("L", (320, 320), color=30)
    draw = ImageDraw.Draw(img)
    # Draw simulated lung fields and bright central mediastinum
    draw.ellipse([30, 40, 140, 260], fill=95)
    draw.ellipse([180, 40, 290, 260], fill=135)
    draw.rectangle([135, 60, 185, 250], fill=200)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_gated_fusion_missing_modality_invariance() -> None:
    model = GatedFusionModel()
    rng = np.random.default_rng(123)
    z_v_1 = rng.normal(size=256).tolist()
    z_v_2 = (rng.normal(size=256) * 5.0).tolist()
    z_t_1 = rng.normal(size=768).tolist()
    z_t_2 = (rng.normal(size=768) * 3.0).tolist()

    # When m_v=0, changing z_v must have zero effect on score or gates
    out_a = model.predict(z_v=z_v_1, z_t=z_t_1, m_v=0, m_t=1, critical_lab_count=1)
    out_b = model.predict(z_v=z_v_2, z_t=z_t_1, m_v=0, m_t=1, critical_lab_count=1)
    assert out_a.vision_gate == 0.0
    assert out_a.modality_mask == [0, 1]
    assert out_a.risk_profile.calibrated_score == out_b.risk_profile.calibrated_score

    # When m_t=0, changing z_t must have zero effect
    out_c = model.predict(z_v=z_v_1, z_t=z_t_1, m_v=1, m_t=0)
    out_d = model.predict(z_v=z_v_1, z_t=z_t_2, m_v=1, m_t=0)
    assert out_c.text_gate == 0.0
    assert out_c.modality_mask == [1, 0]
    assert out_c.risk_profile.calibrated_score == out_d.risk_profile.calibrated_score

    # When both modalities missing [0, 0], returns calibrated valid baseline without NaN
    out_none = model.predict(z_v=z_v_1, z_t=z_t_1, m_v=0, m_t=0, critical_lab_count=2)
    assert out_none.modality_mask == [0, 0]
    assert 0.0 <= out_none.risk_profile.calibrated_score <= 1.0
    assert out_none.risk_profile.risk_tier in {"HIGH", "CRITICAL"}


def test_temperature_calibrator_bounds() -> None:
    cal = TemperatureCalibrator(temperature=1.0)
    low = cal.calibrate(-2.5)
    high = cal.calibrate(3.0)
    assert low.risk_tier == "LOW"
    assert high.risk_tier == "CRITICAL"
    assert 0.0 < low.calibrated_score < high.calibrated_score < 1.0


def test_vision_preprocessing_and_gradcam_overlay() -> None:
    xray_bytes = _make_synthetic_xray_png()
    prep = preprocess_xray_bytes(xray_bytes, filename="cxr.png")
    assert prep.tensor.shape == (1, 3, 224, 224)
    assert prep.display_rgb.shape == (224, 224, 3)

    analyzer = CXRVisionAnalyzer()
    chest_prep = analyzer.preprocess_bytes(xray_bytes, filename="cxr.png", body_part="chest")
    assert chest_prep.tensor.shape == (1, 3, 320, 320)
    vis = analyzer.analyze(chest_prep.tensor, chest_prep.display_rgb, body_part="chest")
    assert vis.m_v == 1
    assert vis.body_part == "chest"
    assert len(vis.embedding_256) == 256
    assert set(vis.findings.keys()) >= {"cardiomegaly", "effusion", "consolidation"}
    assert vis.thresholds["hernia"] == pytest.approx(0.03)
    assert vis.thresholds["pneumonia"] == pytest.approx(0.1285, abs=1e-4)
    assert vis.thresholds["effusion"] == pytest.approx(0.40)
    assert vis.thresholds["infiltration"] == pytest.approx(0.40)

    png_bytes = generate_gradcam_overlay(
        display_rgb=chest_prep.display_rgb,
        feature_map=vis.feature_map,
        classifier_weights=vis.classifier_weights,
    )
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")


def test_biobert_entities_synthesizer_and_differential_flag() -> None:
    encoder = BioBERTEncoder()
    blank = encoder.encode("")
    assert blank.m_t == 0
    assert len(blank.embedding_768) == 768
    assert all(v == 0.0 for v in blank.embedding_768)

    enc = encoder.encode("Patient has cough and dyspnea for 4 days; denies fever or chest pain.")
    assert enc.m_t == 1
    assert len(enc.embedding_768) == 768
    assert "cough" in enc.present_entities
    assert "dyspnea" in enc.present_entities
    assert "fever" in enc.negated_entities
    assert "chest pain" in enc.negated_entities

    # Differential module disabled by default
    disabled = rank_differential_hypotheses(
        labs=[{"test_name": "hemoglobin", "value": 9.0, "flag": "LOW"}],
        vision_findings={"pleural_effusion": 0.75},
        present_entities=["cough"],
        negated_entities=["fever"],
        enabled=False,
    )
    assert disabled == []

    enabled = rank_differential_hypotheses(
        labs=[{"test_name": "hemoglobin", "value": 9.0, "flag": "LOW"}],
        vision_findings={"pleural_effusion": 0.75},
        present_entities=["cough"],
        negated_entities=["fever"],
        enabled=True,
    )
    assert len(enabled) == 2

    # Jinja2 fallback synthesizer
    synth = GroundedBriefSynthesizer(gemini_api_key="", groq_api_key="")
    brief = synth.synthesize_fallback(
        {
            "labs": [{"test_name": "hemoglobin", "display_name": "Hemoglobin", "value": 9.0, "unit": "g/dL", "flag": "LOW", "source_page": 1}],
            "vision_findings": {"pleural_effusion": 0.78},
            "diff_summary": {"red_items": [{"summary": "Hemoglobin dropped 12.1 -> 9.0", "citation": "[Lab PDF p.1]"}]},
            "present_entities": ["cough"],
        }
    )
    assert brief.synthesis_mode == "jinja2_fallback"
    assert "[Lab PDF p.1]" in brief.citations
    assert "[Chest X-Ray]" in brief.citations
    assert "Assistive clinical summary" in brief.disclaimer

    # Prompt sanitization strips bulky z_v / z_t float arrays so clinical facts aren't truncated
    prompt = GroundedBriefSynthesizer._build_prompt(
        {
            "body_part": "chest",
            "z_v": [0.123456] * 256,
            "z_t": [0.654321] * 768,
            "labs": [{"display_name": "Hemoglobin", "value": 9.0, "unit": "g/dL", "flag": "LOW", "source_page": 1}],
            "vision_findings": {"cardiomegaly": 0.81},
            "present_entities": ["dyspnea"],
            "negated_entities": ["fever"],
        }
    )
    assert "0.123456" not in prompt
    assert "0.654321" not in prompt
    assert "[Chest X-Ray]" in prompt
    assert "Hemoglobin" in prompt
    assert "explicitly_negated_findings" in prompt
    aq_urls = GroundedBriefSynthesizer._gemini_endpoints("AQ.demo123")
    assert "generativelanguage.googleapis.com" in aq_urls[0]
    assert "gemini-3.5-flash-lite" in aq_urls[0]
    assert "aiplatform.googleapis.com" in aq_urls[-1]
    assert "generativelanguage.googleapis.com" in GroundedBriefSynthesizer._gemini_endpoints("AIzaDemo123")[0]


@pytest.mark.asyncio
async def test_ai_engine_microservice_end_to_end() -> None:
    ai_app = _load_ai_engine_fastapi_app()
    transport = ASGITransport(app=ai_app)
    xray_bytes = _make_synthetic_xray_png()

    async with AsyncClient(transport=transport, base_url="http://ai-test") as client:
        health = await client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        vis_resp = await client.post(
            "/api/ai/v1/vision/analyze",
            files={"file": ("xray.png", xray_bytes, "image/png")},
        )
        assert vis_resp.status_code == 200
        vis_data = vis_resp.json()
        assert vis_data["m_v"] == 1
        assert base64.b64decode(vis_data["gradcam_png_base64"]).startswith(b"\x89PNG")

        nlp_resp = await client.post(
            "/api/ai/v1/nlp/analyze-rag",
            json={
                "doctor_id": "doc-1",
                "patient_id": "pat-1",
                "case_id": "case-1",
                "clinical_notes": "Persistent cough and dyspnea, no fever.",
                "visit_date": "2025-10-14",
            },
        )
        assert nlp_resp.status_code == 200
        nlp_data = nlp_resp.json()
        assert nlp_data["m_t"] == 1
        assert "cough" in nlp_data["present_entities"]

        fuse_resp = await client.post(
            "/api/ai/v1/fusion/synthesize",
            json={
                "z_v": vis_data["embedding_256"],
                "z_t": nlp_data["embedding_768"],
                "m_v": vis_data["m_v"],
                "m_t": nlp_data["m_t"],
                "labs": [{"test_name": "potassium", "display_name": "Potassium", "value": 6.2, "unit": "mmol/L", "flag": "CRITICAL_HIGH", "source_page": 1}],
                "vision_findings": vis_data["findings"],
                "present_entities": nlp_data["present_entities"],
            },
        )
        assert fuse_resp.status_code == 200
        fuse_data = fuse_resp.json()
        assert fuse_data["modality_mask"] == [1, 1]
        assert fuse_data["brief"]["synthesis_mode"] == "jinja2_fallback"
        assert fuse_data["differential_hypotheses"] == []
        assert fuse_data["fusion_model_mode"] == "onnx"
        assert len(fuse_data["fused_findings"]) == 14


@pytest.mark.asyncio
async def test_chest_only_vision_and_fusion() -> None:
    """Verify Chest CXR + BioBERT + Gated Fusion ONNX models and rejection of non-chest scans."""
    ai_app = _load_ai_engine_fastapi_app()
    transport = ASGITransport(app=ai_app)
    xray_bytes = _make_synthetic_xray_png()

    async with AsyncClient(transport=transport, base_url="http://ai-test") as client:
        health = await client.get("/health")
        assert health.status_code == 200
        hdata = health.json()
        assert hdata["vision_models"] == {"chest": "onnx"}
        assert hdata["biobert_mode"] == "onnx"
        assert hdata["fusion_mode"] == "onnx"

        for unsupported in ("abdomen", "bone_msk", "knee", "spine"):
            bad_resp = await client.post(
                "/api/ai/v1/vision/analyze",
                files={"file": ("xray.png", xray_bytes, "image/png")},
                data={"body_part": unsupported},
            )
            assert bad_resp.status_code == 400

        chest_resp = await client.post(
            "/api/ai/v1/vision/analyze",
            files={"file": ("chest.png", xray_bytes, "image/png")},
            data={"body_part": "chest"},
        )
        assert chest_resp.status_code == 200
        chest_data = chest_resp.json()
        assert chest_data["body_part"] == "chest"
        assert chest_data["model_mode"] == "onnx"
        assert len(chest_data["findings"]) == 14

        chest_fuse = await client.post(
            "/api/ai/v1/fusion/synthesize",
            json={
                "body_part": "chest",
                "z_v": chest_data["embedding_256"],
                "z_t": [0.05] * 768,
                "m_v": 1,
                "m_t": 1,
                "labs": [],
                "vision_findings": chest_data["findings"],
                "vision_top_prob": chest_data["top_probability"],
            },
        )
        assert chest_fuse.status_code == 200
        cf = chest_fuse.json()
        assert cf["fusion_model_mode"] == "onnx"
        assert len(cf["fused_findings"]) == 14
        assert "[Chest X-Ray]" in cf["brief"]["citations"]
