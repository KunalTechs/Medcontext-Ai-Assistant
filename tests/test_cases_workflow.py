"""End-to-end integration tests connecting Backend Orchestrator <-> AI Engine."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import httpx
import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.api.v1.cases import get_orchestrator
from app.core.storage import LocalStorageAdapter, get_storage_adapter
from app.db.session import Base, get_db
from app.main import app
from app.services.ai_client import AIEngineClient
from app.services.orchestrator import CaseOrchestrator


def _load_ai_engine_app():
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


@pytest_asyncio.fixture
async def connected_backend_client(tmp_path: Path):
    """Wire Backend FastAPI directly to AI Engine FastAPI + isolated SQLite & Storage."""
    db_file = tmp_path / "e2e_medcontext.db"
    test_engine = create_async_engine(f"sqlite+aiosqlite:///{db_file}", future=True)
    TestSessionLocal = async_sessionmaker(
        bind=test_engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autoflush=False,
    )
    async with test_engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    storage = LocalStorageAdapter(tmp_path / "storage")
    ai_app = _load_ai_engine_app()
    ai_client = AIEngineClient(
        base_url="http://ai-engine.test",
        transport=ASGITransport(app=ai_app),
    )
    orchestrator = CaseOrchestrator(
        ai_client=ai_client,
        storage=storage,
        session_factory=TestSessionLocal,
    )

    async def override_get_db():
        async with TestSessionLocal() as session:
            yield session

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_storage_adapter] = lambda: storage
    app.dependency_overrides[get_orchestrator] = lambda: orchestrator

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://backend.test",
    ) as client:
        yield client

    app.dependency_overrides.clear()
    await test_engine.dispose()


async def _signup_doctor(client: AsyncClient, email: str, name: str) -> dict[str, str]:
    resp = await client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": "SecurePass123!", "full_name": name},
    )
    assert resp.status_code == 201
    return {"Authorization": f"Bearer {resp.json()['access_token']}"}


@pytest.mark.asyncio
async def test_full_multivisit_orchestration_and_audit_flow(
    connected_backend_client: AsyncClient,
) -> None:
    client = connected_backend_client
    headers_a = await _signup_doctor(client, "dr.alpha@hospital.org", "Dr. Alpha")
    headers_b = await _signup_doctor(client, "dr.beta@hospital.org", "Dr. Beta")

    # 1. Visit 1 via Hospital Simulator (HMS + RIS/PACS X-Ray + LIS Lab PDF + Notes)
    sim_v1 = await client.post(
        "/api/v1/simulator/ingest",
        headers=headers_a,
        json={
            "mrn": "OPD-7788",
            "patient_name": "Arjun Mehta",
            "age": 54,
            "sex": "male",
            "preset_id": "respiratory_deterioration",
            "sync": True,
        },
    )
    assert sim_v1.status_code == 202
    v1_data = sim_v1.json()
    patient_id = v1_data["patient_id"]
    case_v1_id = v1_data["case_run"]["id"]
    assert v1_data["case_run"]["status"] == "COMPLETED"
    assert v1_data["case_run"]["has_vision"] is True
    assert v1_data["case_run"]["has_labs"] is True
    assert v1_data["case_run"]["has_notes"] is True

    # Verify stored artifacts (X-ray, Grad-CAM PNG, Lab PDF) stream cleanly
    gradcam_resp = await client.get(
        f"/api/v1/cases/{case_v1_id}/files/gradcam", headers=headers_a
    )
    assert gradcam_resp.status_code == 200
    assert gradcam_resp.content.startswith(b"\x89PNG")

    pdf_resp = await client.get(
        f"/api/v1/cases/{case_v1_id}/files/lab_pdf", headers=headers_a
    )
    assert pdf_resp.status_code == 200
    assert pdf_resp.content.startswith(b"%PDF-1.4")

    # 2. Visit 2 via Simulator (Follow-up recovery -> triggers Red/Amber/Green Longitudinal Diff!)
    sim_v2 = await client.post(
        "/api/v1/simulator/ingest",
        headers=headers_a,
        json={
            "mrn": "OPD-7788",
            "patient_name": "Arjun Mehta",
            "age": 54,
            "sex": "male",
            "preset_id": "pneumonia_recovery",
            "sync": True,
        },
    )
    assert sim_v2.status_code == 202
    case_v2_id = sim_v2.json()["case_run"]["id"]
    assert sim_v2.json()["case_run"]["status"] == "COMPLETED"

    # Fetch 4-panel CaseWorkspace detail for Visit 2
    detail_v2 = await client.get(f"/api/v1/cases/{case_v2_id}", headers=headers_a)
    assert detail_v2.status_code == 200
    detail = detail_v2.json()
    assert detail["prior_xray_url"] == f"/api/v1/cases/{case_v1_id}/files/xray"
    assert detail["diff_summary"]["has_prior_visit"] is True
    # WBC (15.8 -> 8.4) and CRP (68 -> 4.2) and Creatinine (1.9 -> 0.9) resolved -> Green!
    assert detail["diff_summary"]["counts"]["green"] >= 3
    assert detail["evidence_brief"]["synthesis_mode"] == "jinja2_fallback"

    # 3. Visit 3 via direct multipart upload with MISSING X-ray (only Clinical Notes)
    upload_v3 = await client.post(
        "/api/v1/cases",
        headers=headers_a,
        data={
            "patient_id": patient_id,
            "clinical_notes": "Patient feeling much better; denies cough, fever, or dyspnea.",
            "sync": "true",
        },
    )
    assert upload_v3.status_code == 202
    assert upload_v3.json()["status"] == "COMPLETED"
    assert upload_v3.json()["has_vision"] is False
    assert upload_v3.json()["has_labs"] is False
    assert upload_v3.json()["has_notes"] is True

    # 4. Multi-visit Recharts Lab Trends endpoint
    trends = await client.get(
        f"/api/v1/cases/patients/{patient_id}/trends", headers=headers_a
    )
    assert trends.status_code == 200
    series = trends.json()["series"]
    assert "wbc" in series
    assert len(series["wbc"]) == 2
    assert series["wbc"][0]["value"] == pytest.approx(15.8)
    assert series["wbc"][1]["value"] == pytest.approx(8.4)

    # 5. Clinician Sign-Off -> Immutable Audit Log
    signoff = await client.post(
        f"/api/v1/cases/{case_v2_id}/signoff",
        headers=headers_a,
        json={"action": "APPROVED", "clinician_notes": "Verified labs and CXR resolution."},
    )
    assert signoff.status_code == 201
    assert signoff.json()["action"] == "APPROVED"

    detail_after_sign = await client.get(f"/api/v1/cases/{case_v2_id}", headers=headers_a)
    assert len(detail_after_sign.json()["audit_logs"]) == 1

    # 6. Strict Tenant Isolation: Doctor B cannot view Case V2, artifacts, trends, or sign off
    assert (await client.get(f"/api/v1/cases/{case_v2_id}", headers=headers_b)).status_code == 404
    assert (
        await client.get(f"/api/v1/cases/{case_v2_id}/files/gradcam", headers=headers_b)
    ).status_code == 404
    assert (
        await client.get(f"/api/v1/cases/patients/{patient_id}/trends", headers=headers_b)
    ).status_code == 404
    assert (
        await client.post(
            f"/api/v1/cases/{case_v2_id}/signoff",
            headers=headers_b,
            json={"action": "FLAGGED"},
        )
    ).status_code == 404


@pytest.mark.asyncio
async def test_unsupported_body_part_rejected(
    connected_backend_client: AsyncClient,
) -> None:
    """Verify Chest-only backend rejects non-chest body_part values cleanly."""
    client = connected_backend_client
    headers = await _signup_doctor(client, "dr.chest@hospital.org", "Dr. Chest")

    sim_chest = await client.post(
        "/api/v1/simulator/ingest",
        headers=headers,
        json={
            "mrn": "CHEST-101",
            "patient_name": "Meera Nair",
            "age": 62,
            "sex": "female",
            "preset_id": "respiratory_deterioration",
            "sync": True,
        },
    )
    assert sim_chest.status_code == 202
    chest_data = sim_chest.json()
    patient_id = chest_data["patient_id"]
    chest_case_id = chest_data["case_run"]["id"]

    xray_bytes = (
        await client.get(f"/api/v1/cases/{chest_case_id}/files/xray", headers=headers)
    ).content

    upload_knee = await client.post(
        "/api/v1/cases",
        headers=headers,
        data={
            "patient_id": patient_id,
            "body_part": "knee",
            "clinical_notes": "Chronic right knee pain on stairs.",
            "sync": "true",
        },
        files={"xray_file": ("knee_ap.png", xray_bytes, "image/png")},
    )
    assert upload_knee.status_code == 400


@pytest.mark.asyncio
async def test_delete_patient_cascades_visits_files_and_vectors(
    connected_backend_client: AsyncClient,
) -> None:
    """Verify doctor can delete an owned patient along with visits, files, and Qdrant chunks."""
    client = connected_backend_client
    headers_a = await _signup_doctor(client, "dr.del.a@hospital.org", "Dr. Del A")
    headers_b = await _signup_doctor(client, "dr.del.b@hospital.org", "Dr. Del B")

    sim = await client.post(
        "/api/v1/simulator/ingest",
        headers=headers_a,
        json={
            "mrn": "DEL-001",
            "patient_name": "Delete Target",
            "age": 48,
            "sex": "male",
            "preset_id": "respiratory_deterioration",
            "sync": True,
        },
    )
    assert sim.status_code == 202
    patient_id = sim.json()["patient_id"]
    case_id = sim.json()["case_run"]["id"]

    # Confirm case, artifacts, and trends exist before deletion
    assert (await client.get(f"/api/v1/cases/{case_id}", headers=headers_a)).status_code == 200
    assert (await client.get(f"/api/v1/cases/{case_id}/files/xray", headers=headers_a)).status_code == 200

    # Doctor B must NOT be able to delete Doctor A's patient
    assert (await client.delete(f"/api/v1/patients/{patient_id}", headers=headers_b)).status_code == 404

    # Doctor A deletes patient and all history
    del_resp = await client.delete(f"/api/v1/patients/{patient_id}", headers=headers_a)
    assert del_resp.status_code == 204

    assert (await client.get(f"/api/v1/patients/{patient_id}", headers=headers_a)).status_code == 404
    assert (await client.get(f"/api/v1/cases/{case_id}", headers=headers_a)).status_code == 404
    assert (await client.get(f"/api/v1/cases/{case_id}/files/xray", headers=headers_a)).status_code == 404
    assert (await client.get("/api/v1/cases", headers=headers_a)).json() == []
