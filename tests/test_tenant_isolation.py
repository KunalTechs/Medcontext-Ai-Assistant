"""Multi-tenant isolation and authentication tests for backend API & storage."""

from __future__ import annotations

from pathlib import Path

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.core.storage import LocalStorageAdapter
from app.db.session import Base, get_db
from app.main import app
from nlp_rag_pipeline import BioBERTEncoder, PatientQdrantStore


@pytest_asyncio.fixture
async def client_and_db(tmp_path: Path):
    """Provide an isolated async SQLite DB and FastAPI AsyncClient per test."""
    db_file = tmp_path / "test_medcontext.db"
    test_engine = create_async_engine(f"sqlite+aiosqlite:///{db_file}", future=True)
    TestSessionLocal = async_sessionmaker(
        bind=test_engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autoflush=False,
    )

    async with test_engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    async def override_get_db():
        async with TestSessionLocal() as session:
            yield session

    app.dependency_overrides[get_db] = override_get_db
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        yield client
    app.dependency_overrides.clear()
    await test_engine.dispose()


async def _register_and_get_headers(
    client: AsyncClient,
    email: str,
    full_name: str,
) -> tuple[dict[str, str], str]:
    resp = await client.post(
        "/api/v1/auth/register",
        json={
            "email": email,
            "password": "StrongPassword123!",
            "full_name": full_name,
            "specialty": "Internal Medicine",
        },
    )
    assert resp.status_code == 201
    data = resp.json()
    headers = {"Authorization": f"Bearer {data['access_token']}"}
    return headers, data["doctor"]["id"]


@pytest.mark.asyncio
async def test_health_and_auth_flow(client_and_db: AsyncClient) -> None:
    health = await client_and_db.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.json()["enable_differential_module"] is False

    headers, doctor_id = await _register_and_get_headers(
        client_and_db, "dr.a@hospital.org", "Dr. Aarav"
    )

    me = await client_and_db.get("/api/v1/auth/me", headers=headers)
    assert me.status_code == 200
    assert me.json()["id"] == doctor_id
    assert me.json()["account_tier"] == "free"

    # Duplicate signup rejected
    dup = await client_and_db.post(
        "/api/v1/auth/register",
        json={
            "email": "dr.a@hospital.org",
            "password": "StrongPassword123!",
            "full_name": "Dr. Duplicate",
        },
    )
    assert dup.status_code == 409

    # Login with valid and invalid credentials
    good_login = await client_and_db.post(
        "/api/v1/auth/login",
        json={"email": "dr.a@hospital.org", "password": "StrongPassword123!"},
    )
    assert good_login.status_code == 200

    bad_login = await client_and_db.post(
        "/api/v1/auth/login",
        json={"email": "dr.a@hospital.org", "password": "WrongPassword"},
    )
    assert bad_login.status_code == 401


@pytest.mark.asyncio
async def test_doctor_a_cannot_access_doctor_b_patients(client_and_db: AsyncClient) -> None:
    headers_a, doctor_a_id = await _register_and_get_headers(
        client_and_db, "doctor.a@clinic.in", "Dr. A"
    )
    headers_b, doctor_b_id = await _register_and_get_headers(
        client_and_db, "doctor.b@clinic.in", "Dr. B"
    )

    # Doctor A creates a patient
    create_a = await client_and_db.post(
        "/api/v1/patients",
        headers=headers_a,
        json={"full_name": "Rohan Sharma", "mrn": "MRN-101", "age": 52, "sex": "male"},
    )
    assert create_a.status_code == 201
    patient_a = create_a.json()
    assert patient_a["doctor_id"] == doctor_a_id
    patient_a_id = patient_a["id"]

    # Doctor B creates a different patient
    create_b = await client_and_db.post(
        "/api/v1/patients",
        headers=headers_b,
        json={"full_name": "Priya Verma", "mrn": "MRN-202", "age": 36, "sex": "female"},
    )
    assert create_b.status_code == 201
    assert create_b.json()["doctor_id"] == doctor_b_id

    # Doctor B lists patients -> sees ONLY Priya Verma, never Rohan Sharma
    list_b = await client_and_db.get("/api/v1/patients", headers=headers_b)
    assert list_b.status_code == 200
    names_b = [p["full_name"] for p in list_b.json()]
    assert names_b == ["Priya Verma"]

    # Doctor B cannot read, update, check history, or delete Doctor A's patient
    assert (await client_and_db.get(f"/api/v1/patients/{patient_a_id}", headers=headers_b)).status_code == 404
    assert (
        await client_and_db.patch(
            f"/api/v1/patients/{patient_a_id}",
            headers=headers_b,
            json={"age": 99},
        )
    ).status_code == 404
    assert (
        await client_and_db.get(f"/api/v1/patients/{patient_a_id}/history", headers=headers_b)
    ).status_code == 404
    assert (
        await client_and_db.delete(f"/api/v1/patients/{patient_a_id}", headers=headers_b)
    ).status_code == 404

    # Doctor A can still read & search their own patient
    search_a = await client_and_db.get("/api/v1/patients?search=MRN-101", headers=headers_a)
    assert search_a.status_code == 200
    assert len(search_a.json()) == 1
    assert search_a.json()[0]["id"] == patient_a_id


def test_local_storage_blocks_path_traversal(tmp_path: Path) -> None:
    storage = LocalStorageAdapter(tmp_path / "vault")
    key = storage.save_bytes("doc_1/pat_2/lab.pdf", b"%PDF-1.4 sample")
    assert storage.exists(key)
    assert storage.read_bytes(key) == b"%PDF-1.4 sample"

    with pytest.raises(ValueError, match="Unsafe storage key"):
        storage.save_bytes("../../outside.txt", b"escape")


def test_qdrant_enforces_doctor_id_and_patient_id_isolation() -> None:
    store = PatientQdrantStore(in_memory=True)
    encoder = BioBERTEncoder()

    note_a = "Patient complains of persistent productive cough and right lower lobe crackles."
    note_b = "Patient presents with severe headache and elevated blood pressure."
    vec_a = encoder.encode(note_a).embedding_768
    vec_b = encoder.encode(note_b).embedding_768

    store.upsert_patient_chunk(
        doctor_id="doctor-A",
        patient_id="patient-shared-id",
        case_id="case-a1",
        text=note_a,
        vector=vec_a,
        source_label="[Note: 10-Oct]",
        visit_date="2025-10-10",
    )
    store.upsert_patient_chunk(
        doctor_id="doctor-B",
        patient_id="patient-shared-id",
        case_id="case-b1",
        text=note_b,
        vector=vec_b,
        source_label="[Note: 11-Oct]",
        visit_date="2025-10-11",
    )

    # Doctor B searching with Doctor A's exact query vector must NEVER see Doctor A's chunk
    results_b = store.search_patient_history(
        doctor_id="doctor-B",
        patient_id="patient-shared-id",
        query_vector=vec_a,
        limit=5,
    )
    assert len(results_b) == 1
    assert "headache" in results_b[0].text
    assert "crackles" not in results_b[0].text

    # Missing tenant identifiers must raise ValueError
    with pytest.raises(ValueError, match="doctor_id"):
        store.search_patient_history(doctor_id="", patient_id="patient-shared-id", query_vector=vec_a)
    with pytest.raises(ValueError, match="patient_id"):
        store.search_patient_history(doctor_id="doctor-A", patient_id="", query_vector=vec_a)
